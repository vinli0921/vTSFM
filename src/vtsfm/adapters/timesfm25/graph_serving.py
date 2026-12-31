"""Try the experimental fixed shape. Use standard eager execution if it does not fit."""

import os
import threading
from time import perf_counter

import torch

from .graph_config import (
    DYNAMIC_FORECAST_MODE, DYNAMIC_GRAPH_BUSY_HITS, DYNAMIC_GRAPH_FREE_BYTES, DYNAMIC_GRAPH_HITS,
    DYNAMIC_GRAPH_IDLE_SECONDS, DYNAMIC_GRAPH_LIMIT, DYNAMIC_GRAPH_MAX_SHAPE, FORECAST_GRAPH_SHAPE,
    FUSED_GRAPH_SHAPE, format_layout,
)


def _prepare_fp32(runtime):
    parameter = next(runtime.model.parameters())
    if (parameter.device.type != 'cuda' or parameter.dtype != torch.float32
            or os.environ.get('NVIDIA_TF32_OVERRIDE') != '0'):
        raise ValueError('TimesFM forecast mode requires CUDA FP32 with TF32 disabled')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return parameter


def _cudart():
    """Return the CUDA runtime library this process already loaded (Linux only)."""
    import ctypes

    with open('/proc/self/maps') as maps:
        paths = {line.split()[-1] for line in maps if 'libcudart.so' in line and line.split()[-1].startswith('/')}
    if not paths:
        raise RuntimeError('TimesFM dynamic forecast could not find the loaded CUDA runtime')
    library = ctypes.CDLL(sorted(paths)[0])
    library.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    return library


def new_private_stream(device):
    """Create a CUDA stream outside PyTorch's pool, so no other owner can share it.

    PyTorch caches one cuBLAS (and cuBLASLt) workspace per handle and stream, and destroying a
    CUDA graph clears every workspace cached for its capture stream (``CUDAGraph::reset`` in
    PyTorch 2.14). Owners that share a stream therefore lose the workspace their graphs still
    use when another owner on that stream is evicted, and the next capture's ``empty_cache``
    can unmap it. ``torch.cuda.Stream`` hands out 32 pooled handles, so only a stream of its
    own keeps each workspace alive exactly as long as the one graph that uses it.

    The stream is never destroyed: caller tensors recorded on it may be freed later, and the
    caching allocator then records an event on it. The dynamic policy reuses closed owners'
    streams instead, so it creates at most its owner limit plus one.
    """
    import ctypes

    handle = ctypes.c_void_p()
    with torch.cuda.device(device):
        # 1 is cudaStreamNonBlocking, as for PyTorch's pooled side streams.
        error = _cudart().cudaStreamCreateWithFlags(ctypes.byref(handle), 1)
    if error:
        raise RuntimeError(f'cudaStreamCreateWithFlags failed with CUDA error {error}')
    return torch.cuda.ExternalStream(handle.value, device=device)



class ServingFixedForecast:
    def __init__(self, mode, shape=FORECAST_GRAPH_SHAPE):
        self.mode, self.shape = mode, shape
        # W3 captures four independent singleton projections per sign. Other
        # graphs capture one request with all its series in the same projection.
        self.request_rows = (1,) * shape[0] if shape == FUSED_GRAPH_SHAPE else (shape[0],)
        self.backend, execution = mode.split('-')
        self.capture = execution == 'graph'
        self.owner = None
        self.setup = None
        self.calls = self.fallbacks = self.capture_attempts = self.graph_replays = 0
        self.lock = threading.Lock()

    def try_forecast(self, context, horizon, *, prevalidated=False, request_rows=None):
        """Run a matching forecast or return ``None`` for eager fallback."""
        with self.lock:
            rows, width = context.shape
            fixed_rows, fixed_width, fixed_horizon = self.shape
            valid_rows = 1 <= rows <= fixed_rows if self.shape == FUSED_GRAPH_SHAPE else rows == fixed_rows
            partition = (rows,) if request_rows is None else request_rows
            # Left NaNs mark ragged histories. Use the ordinary decoder even
            # when the padded width matches the fixed shape.
            if (not valid_rows or partition != self.request_rows[:rows]
                    or (width, horizon) != (fixed_width, fixed_horizon)
                    or (not prevalidated and not torch.isfinite(context).all())):
                self.fallbacks += 1
                return None
            if self.owner is None:
                raise RuntimeError('TimesFM fixed forecast owner was not initialized by the routing worker')
            before = self.owner.replay_count
            if rows < fixed_rows:
                # Repeat one valid history to fill the unused rows. Each row
                # has an independent mask. Return only the requested rows.
                context = torch.cat((context, context[:1].expand(fixed_rows - rows, -1)))
            output = self.owner.run(context.contiguous(), prevalidated=True)
            self.graph_replays += self.owner.replay_count - before
            self.calls += 1
            return output if rows == fixed_rows else output[:rows].clone()

    @torch.inference_mode()
    def warm(self, runtime):
        with self.lock:
            if self.owner is None:
                self._create(runtime)

    def _create(self, runtime):
        from .full_graph import FixedForecast

        parameter = _prepare_fp32(runtime)
        # Check free memory after vLLM startup. Apply the same minimum to
        # both backends for one fixed forecast.
        free_bytes, _ = torch.cuda.mem_get_info(parameter.device)
        if free_bytes < 512 * 1024**2:
            raise RuntimeError('TimesFM fixed forecast setup requires at least 512 MiB free GPU memory')
        self.capture_attempts += int(self.capture)
        rows, context_length, horizon = self.shape
        context = torch.zeros((rows, context_length), dtype=parameter.dtype, device=parameter.device)
        self.owner = FixedForecast(runtime, context, horizon, backend=self.backend, capture=self.capture,
                                   request_rows=self.request_rows)
        self.setup = dict(self.owner.setup, free_bytes_before=free_bytes)

    def snapshot(self):
        with self.lock:
            arena = self.owner.stepper.arena if self.owner is not None and self.backend == 'paged' else None
            return {'mode': self.mode, 'shape': self.shape, 'calls': self.calls, 'fallbacks': self.fallbacks,
                    'graph_replays': self.graph_replays, 'capture_attempts': self.capture_attempts,
                    'setup': self.setup, 'fixed_pool_bytes': arena.cache_bytes if arena else 0,
                    'leased_cache_bytes': arena.leased_cache_bytes if arena else 0}

    def close(self):
        with self.lock:
            if self.owner is not None:
                self.owner.close()
                self.owner = None


class DynamicFixedForecast:
    """Capture repeated call layouts while serving and replay them (experimental).

    A layout is the rows of each request in the call, the context length in
    whole patches and the horizon in whole output blocks. Its third call (or its ninth while requests arrive
    back to back) builds a dense ``FixedForecast`` inside that request. The
    `limit` most recently used owners stay resident. Unseen layouts, layouts
    beyond the owner limits and failed captures run eagerly. Every owner
    captures and replays on a CUDA stream of its own (see ``new_private_stream``).
    """

    dynamic = True

    def __init__(self, limit=DYNAMIC_GRAPH_LIMIT, clock=perf_counter, owner_type=None, warm_layouts=()):
        self.mode, self.shape, self.limit, self.clock = DYNAMIC_FORECAST_MODE, None, limit, clock
        # Layouts to capture in warm(), most useful first: the last listed is evicted first.
        self.warm_layouts = tuple(warm_layouts)
        if len(self.warm_layouts) > limit:
            raise ValueError(f'{len(self.warm_layouts)} startup layouts exceed the graph limit {limit}')
        # Tests replace the owner; the default imports the model package on first capture.
        self.owner_type = owner_type
        self.runtime = self.last_finished = None
        # Each live owner has a private stream that no other live owner uses. Streams of closed
        # owners wait in free_streams for the next capture. Tests replace new_stream.
        self.new_stream, self.free_streams, self.streams_created = new_private_stream, [], 0
        self.owners, self.hits, self.failed = {}, {}, set()
        self.calls = self.fallbacks = self.capture_attempts = self.graph_replays = 0
        self.evictions = self.deferred = self.low_memory_skips = 0
        self.capture_seconds = self.startup_seconds = 0.
        self.startup_captures = 0
        # Replays per layout key, kept after eviction.
        self.replays = {}
        self.lock = threading.Lock()

    @torch.inference_mode()
    def warm(self, runtime):
        with self.lock:
            parameter = _prepare_fp32(runtime)
            self.runtime = runtime
            if self.warm_layouts:
                self._capture_startup_layouts(parameter)

    def _capture_startup_layouts(self, parameter):
        """Capture the listed layouts before the worker is ready; see DYNAMIC_GRAPH_WARM_ENV."""
        started = perf_counter()
        try:
            for key in self.warm_layouts:
                if torch.cuda.mem_get_info(parameter.device)[0] < DYNAMIC_GRAPH_FREE_BYTES:
                    # Too little free memory: the layout runs eagerly and may be captured later.
                    self.low_memory_skips += 1
                    continue
                partition, width, _ = key
                example = torch.zeros((sum(partition), width), dtype=parameter.dtype, device=parameter.device)
                # No eager call has settled this layout's allocations yet, so use three warmups.
                owner = self._capture(key, example, warmups=3)
                if owner is None:
                    # The capture ran out of memory: keep this layout eager for good.
                    self.failed.add(key)
                    continue
                self.owners[key] = owner
                self.replays.setdefault(key, 0)
                self.startup_captures += 1
            # Eviction takes the first entry, so reverse: the head of the list stays longest.
            self.owners = dict(reversed(self.owners.items()))
        except BaseException:
            # Any other error fails the launch with nothing left resident.
            owners, self.owners = self.owners, {}
            for owner in owners.values():
                self._close_owner(owner)
            self.runtime = None
            raise
        finally:
            self.startup_seconds = perf_counter() - started

    def _owner(self, key, context):
        """Return the owner for this layout, or None while it should run eagerly."""
        owner = self.owners.pop(key, None)
        if owner is None:
            self.hits[key] = self.hits.get(key, 0) + 1
            if key in self.failed or self.hits[key] <= DYNAMIC_GRAPH_HITS:
                return None
            idle = self.last_finished is None or self.clock() - self.last_finished >= DYNAMIC_GRAPH_IDLE_SECONDS
            if not idle and self.hits[key] <= DYNAMIC_GRAPH_BUSY_HITS:
                # Requests are waiting behind this call; capture this layout later.
                self.deferred += 1
                return None
            if torch.cuda.mem_get_info(context.device)[0] < DYNAMIC_GRAPH_FREE_BYTES:
                # Too little free memory to capture. Keep the resident owners (evicting one first
                # would drain the cache on every retry while memory stays short) and retry this
                # layout after the usual eager calls, since memory may free up later.
                self.hits.pop(key, None)
                self.low_memory_skips += 1
                return None
            if len(self.owners) >= self.limit:
                # Dicts keep insertion order and replays reinsert, so the first is the least recent.
                oldest = next(iter(self.owners))
                self._close_owner(self.owners.pop(oldest))
                # An evicted layout needs DYNAMIC_GRAPH_HITS eager calls again.
                self.hits.pop(oldest, None)
                self.evictions += 1
            owner = self._capture(key, context)
            if owner is None:
                # The capture itself ran out of memory: keep this layout eager for good.
                self.failed.add(key)
                return None
        self.owners[key] = owner
        return owner

    def _capture(self, key, context, warmups=1):
        if self.owner_type is None:
            from .full_graph import FixedForecast

            self.owner_type = FixedForecast
        partition, _, horizon = key
        self.capture_attempts += 1
        started = perf_counter()
        stream = self._take_stream(context.device)
        try:
            # A layout that already ran eagerly needs one pass on the capture stream to
            # settle its allocations, including this stream's cuBLAS workspace.
            # A capture while serving delays this request.
            # The owner needs a finite example; replays then carry the left padding as NaN.
            return self.owner_type(self.runtime, torch.nan_to_num(context), horizon, backend='dense',
                                   capture=True, warmups=warmups, request_rows=partition, stream=stream)
        except torch.OutOfMemoryError:
            # Keep serving this layout eagerly instead of failing the request.
            # A failed owner has already synchronized and closed its partial setup.
            self.free_streams.append(stream)
            torch.cuda.empty_cache()
            return None
        except BaseException:
            self.free_streams.append(stream)
            raise
        finally:
            self.capture_seconds += perf_counter() - started

    def _take_stream(self, device):
        if self.free_streams:
            return self.free_streams.pop()
        self.streams_created += 1
        return self.new_stream(device)

    def _close_owner(self, owner):
        # close synchronizes the owner's stream and destroys its graph (clearing this stream's cuBLAS
        # workspace) before the next capture reuses the stream.
        owner.close()
        self.free_streams.append(owner.stream)

    def try_forecast(self, context, horizon, *, prevalidated=False, request_rows=None, observed=None):
        """Replay a captured layout or return ``None`` for eager execution.

        ``observed`` marks a patch-padded call: histories of unequal length
        that pad to the same patch count. Nearby calls share one owner. The
        width pads on the left to a whole patch with NaN, which the stepper
        masks exactly as it pads a shorter history. The horizon rounds up to
        whole output blocks and the output keeps its own steps. Single-row
        requests round up to a power of two by repeating the first history.
        """
        with self.lock:
            if self.runtime is None:
                raise RuntimeError('TimesFM dynamic forecast was not initialized by the routing worker')
            rows, width = context.shape
            max_rows, max_width, max_horizon = DYNAMIC_GRAPH_MAX_SHAPE
            partition = (rows,) if request_rows is None else tuple(request_rows)
            patch, block = self.runtime.model.p, self.runtime.model.o
            graph_width = -(-width // patch) * patch
            graph_horizon = min(-(-horizon // block) * block, max_horizon)
            graph_rows = rows
            if all(n == 1 for n in partition):
                graph_rows = 1 << (rows - 1).bit_length()
            if (graph_rows > max_rows or graph_width > max_width or horizon > max_horizon
                    or (observed is None and not prevalidated and not torch.isfinite(context).all())):
                self.fallbacks += 1
                return None
            if observed is not None:
                # The caller checked that padding is on the left and inside the first patch.
                context = context.masked_fill(~observed, torch.nan)
            if graph_width > width:
                context = torch.nn.functional.pad(context, (graph_width - width, 0), value=torch.nan)
            if graph_rows > rows:
                context = torch.cat((context, context[:1].expand(graph_rows - rows, -1)))
                partition = (1,) * graph_rows
            context = context.contiguous()
            key = (partition, graph_width, graph_horizon)
            owner = self._owner(key, context)
            if owner is None:
                self.fallbacks += 1
                return None
            before = owner.replay_count
            output = owner.run(context, prevalidated=True)
            self.graph_replays += owner.replay_count - before
            self.replays[key] = self.replays.get(key, 0) + owner.replay_count - before
            self.calls += 1
            self.last_finished = self.clock()
            if graph_rows > rows or graph_horizon > horizon:
                # Own compact storage instead of a view into the larger result.
                output = output[:rows, :, :horizon].clone()
            return output

    def finished(self):
        """Record the end of an eager call, so the next call can tell whether the worker was idle."""
        self.last_finished = self.clock()

    def snapshot(self):
        with self.lock:
            return {'mode': self.mode, 'shape': None, 'calls': self.calls, 'fallbacks': self.fallbacks,
                    'graph_replays': self.graph_replays, 'capture_attempts': self.capture_attempts,
                    'setup': {'capture_seconds': self.capture_seconds, 'startup_seconds': self.startup_seconds},
                    'fixed_pool_bytes': 0,
                    'leased_cache_bytes': 0, 'dynamic': True, 'resident_graphs': len(self.owners),
                    'evictions': self.evictions, 'failed_captures': len(self.failed),
                    'deferred_captures': self.deferred,
                    'low_memory_skips': self.low_memory_skips, 'private_streams': self.streams_created,
                    'startup_captures': self.startup_captures, 'startup_seconds': self.startup_seconds,
                    # Most used first, in the form VTSFM_TIMESFM_FORECAST_GRAPH_WARM accepts.
                    'replays_by_layout': {format_layout(key): count for key, count in sorted(
                        self.replays.items(), key=lambda item: -item[1])}}

    def close(self):
        with self.lock:
            owners, self.owners = self.owners, {}
            for owner in owners.values():
                self._close_owner(owner)
            # The streams stay alive until the process exits (see new_private_stream).
