"""FP32 CUDA graphs for Toto whole forecasts."""

from threading import Lock
from time import perf_counter

import torch
import torch.nn.functional as F

from .graph_config import (
    DYNAMIC_GRAPH_BUSY_HITS, DYNAMIC_GRAPH_FREE_BYTES, DYNAMIC_GRAPH_HITS, DYNAMIC_GRAPH_IDLE_SECONDS, DYNAMIC_GRAPH_LIMIT, FUSED_GRAPH_SHAPES,
)
from .spec import DECODE_BLOCK_SIZE


def _cudart():
    """Return the CUDA runtime library this process already loaded (Linux only)."""
    import ctypes

    with open('/proc/self/maps') as maps:
        paths = {line.split()[-1] for line in maps if 'libcudart.so' in line and line.split()[-1].startswith('/')}
    if not paths:
        raise RuntimeError('Dynamic CUDA graphs could not find the loaded CUDA runtime')
    library = ctypes.CDLL(sorted(paths)[0])
    library.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    return library


def new_private_stream(device):
    """Create a CUDA stream outside PyTorch's pool, so no other live capture can share it.

    PyTorch caches one cuBLAS (and cuBLASLt) workspace per handle and stream, and destroying a
    CUDA graph clears every workspace cached for its capture stream (``CUDAGraph::reset`` in
    PyTorch 2.14). Captures that share a stream therefore lose the workspace their graphs still
    use when another capture on that stream is evicted, and the next capture's ``empty_cache``
    can unmap it. ``torch.cuda.Stream`` hands out 32 pooled handles, so only a stream of its
    own keeps each workspace alive exactly as long as the one graph that uses it. The stream is
    never destroyed: caller tensors recorded on it may be freed later. The dynamic cache reuses
    closed captures' streams instead, so it creates at most its limit plus one.
    """
    import ctypes

    handle = ctypes.c_void_p()
    with torch.cuda.device(device):
        # 1 is cudaStreamNonBlocking, as for PyTorch's pooled side streams.
        error = _cudart().cudaStreamCreateWithFlags(ctypes.byref(handle), 1)
    if error:
        raise RuntimeError(f'cudaStreamCreateWithFlags failed with CUDA error {error}')
    return torch.cuda.ExternalStream(handle.value, device=device)


class _Capture:
    """Own one graph and the buffers whose addresses it uses."""

    def __init__(self, runtime, device, shape, warmups=3, stream=None):
        self.device = device
        self.warmups = warmups
        # The dynamic cache passes a private stream per live capture (see new_private_stream).
        self.stream = torch.cuda.Stream(device=device) if stream is None else stream
        self.decode_cache = None
        rows, width, horizon = shape
        model = runtime.model
        if horizon <= DECODE_BLOCK_SIZE:
            self._capture(runtime, rows, width, horizon)
            return
        # Multi-block graphs must keep their KV buffers when eager fallback
        # replaces the model's cache.
        eager_cache, eager_key = model._kv_cache, model._kv_cache_key
        model._kv_cache = model._kv_cache_key = None
        try:
            self._capture(runtime, rows, width, horizon)
            self.decode_cache = model._kv_cache
        finally:
            model._kv_cache, model._kv_cache_key = eager_cache, eager_key

    def _capture(self, runtime, rows, width, horizon):
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.context = torch.zeros((rows, width), dtype=torch.float32, device=self.device)
            self.observed = torch.ones((rows, width), dtype=torch.bool, device=self.device)
            for _ in range(self.warmups):
                runtime._forecast(self.context, self.observed, horizon)
        self.stream.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = runtime._forecast(self.context, self.observed, horizon)
        self.stream.synchronize()

    def replay(self, context, observed):
        if (context.device != self.device or observed.device != self.device
                or context.dtype != torch.float32 or observed.dtype != torch.bool
                or observed.shape != context.shape):
            raise ValueError('Toto CUDA graph requires matching FP32 values and bool mask on its device')

        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            context.record_stream(self.stream)
            observed.record_stream(self.stream)
            self.context.copy_(context)
            self.observed.copy_(observed)
            self.graph.replay()
            # Pooling may still need the result when this shape runs again.
            output = self.output.clone()
        caller.wait_stream(self.stream)
        output.record_stream(caller)
        return output

    def close(self):
        self.stream.synchronize()
        self.graph.reset()


class TotoForecastGraph:
    """Replay captured whole-forecast graphs; other call shapes run eagerly.

    A fixed shape or 'fused' captures its graphs at worker startup. 'dynamic'
    (experimental) captures a call shape after DYNAMIC_GRAPH_HITS eager calls and
    keeps the `limit` most recently used graphs. A capture runs
    inside the request that triggers it.
    """

    def __init__(self, shape, dynamic_shape=None, limit=DYNAMIC_GRAPH_LIMIT, clock=perf_counter, warm_shapes=()):
        self.limit = limit
        # Dynamic shapes to capture in warm(), most useful first: the last listed is evicted first.
        self.warm_shapes = tuple(warm_shapes)
        if self.warm_shapes and shape != 'dynamic':
            raise ValueError('A Toto startup graph list requires the dynamic graph mode')
        if len(self.warm_shapes) > limit:
            raise ValueError(f'{len(self.warm_shapes)} startup shapes exceed the graph limit {limit}')
        self.startup_captures = 0
        self.clock = clock
        self.last_finished = None
        self.deferred = 0
        self.dynamic = shape == 'dynamic'
        # Maps a call's (rows, width, horizon) to the graph shape that serves it.
        self.dynamic_shape = dynamic_shape
        self.shape = None if shape in ('fused', 'dynamic') else shape
        fixed = () if self.dynamic else FUSED_GRAPH_SHAPES if shape == 'fused' else (shape,)
        self.replays = dict.fromkeys(fixed, 0)
        self.lock = Lock()
        self.captures = {}
        self.setup = None
        self.fallbacks = self.capture_attempts = 0
        self.runtime = self.device = None
        # Each live dynamic capture has a private stream; closed captures return theirs here.
        self.free_streams, self.streams_created = [], 0
        self.hits = {}
        self.failed = set()
        self.evictions = self.low_memory_skips = 0

    @torch.inference_mode()
    def warm(self, runtime):
        with self.lock:
            if self.runtime is not None:
                return
            parameter = next(runtime.model.parameters())
            device = parameter.device
            if device.type != 'cuda' or parameter.dtype != torch.float32:
                raise ValueError('Toto CUDA graph replay requires CUDA FP32 weights')
            if self.dynamic:
                self.runtime, self.device = runtime, device
                self.setup = {'seconds': 0.0, 'capture_seconds': 0.0}
                if self.warm_shapes:
                    self._capture_startup_shapes()
                return

            with torch.cuda.device(device):
                started = perf_counter()
                free_bytes, _ = torch.cuda.mem_get_info(device)
                reserved_before = torch.cuda.memory_reserved(device)
                allocated_before = torch.cuda.memory_allocated(device)
                captures = {}
                try:
                    for shape in self.replays:
                        self.capture_attempts += 1
                        captures[shape] = _Capture(runtime, device, shape)
                except BaseException:
                    for capture in captures.values():
                        capture.close()
                    raise
                self.captures = captures
                self.runtime, self.device = runtime, device
                self.setup = {
                    'seconds': perf_counter() - started,
                    'free_bytes_before': free_bytes,
                    'allocated_delta_bytes': torch.cuda.memory_allocated(device) - allocated_before,
                    'reserved_delta_bytes': torch.cuda.memory_reserved(device) - reserved_before,
                }

    def _capture_dynamic(self, shape, idle):
        """Return a capture for this shape, or None while it should run eagerly."""
        capture = self.captures.pop(shape, None)
        if capture is None:
            self.hits[shape] = self.hits.get(shape, 0) + 1
            if shape in self.failed or self.hits[shape] <= DYNAMIC_GRAPH_HITS:
                return None
            if not idle and self.hits[shape] <= DYNAMIC_GRAPH_BUSY_HITS:
                # Requests are waiting behind this call; capture this shape later.
                self.deferred += 1
                return None
            if torch.cuda.mem_get_info(self.device)[0] < DYNAMIC_GRAPH_FREE_BYTES:
                # Too little free memory to capture. Keep the resident captures (evicting one first
                # would drain the cache on every retry while memory stays short) and retry this
                # shape after the usual eager calls, since memory may free up later.
                self.hits.pop(shape, None)
                self.low_memory_skips += 1
                return None
            if len(self.captures) >= self.limit:
                # Dicts keep insertion order and replays reinsert, so the first is the least recent.
                oldest = next(iter(self.captures))
                self._close_capture(self.captures.pop(oldest))
                # An evicted shape needs DYNAMIC_GRAPH_HITS eager calls again, so
                # more hot shapes than the limit do not recapture on every call.
                self.hits.pop(oldest, None)
                self.evictions += 1
            # The shape already ran eagerly, so one pass on the capture stream is enough
            # to settle its allocations. Captures delay this request.
            capture = self._new_capture(shape, warmups=1)
            if capture is None:
                return None
        self.captures[shape] = capture
        return capture

    def _capture_startup_shapes(self):
        """Capture the listed shapes before the worker is ready, in order; see DYNAMIC_GRAPH_WARM_ENV."""
        started = perf_counter()
        try:
            for shape in self.warm_shapes:
                if torch.cuda.mem_get_info(self.device)[0] < DYNAMIC_GRAPH_FREE_BYTES:
                    # Too little free memory: the shape runs eagerly and may be captured later.
                    self.low_memory_skips += 1
                    continue
                # No eager call has settled this shape's allocations yet, so use three warmups.
                # A capture that runs out of memory marks the shape failed; it then runs eagerly.
                capture = self._new_capture(shape, warmups=3)
                if capture is not None:
                    self.captures[shape] = capture
                    self.startup_captures += 1
            # Eviction takes the first entry, so reverse: the head of the list stays longest.
            self.captures = dict(reversed(self.captures.items()))
        except BaseException:
            # Any other error fails the launch with nothing left resident.
            captures, self.captures = self.captures, {}
            for capture in captures.values():
                self._close_capture(capture)
            self.runtime = self.device = None
            raise
        finally:
            self.setup['seconds'] = perf_counter() - started

    def _new_capture(self, shape, warmups):
        """Capture one dynamic shape, or mark it failed and return None when the capture runs out of memory."""
        self.capture_attempts += 1
        started = perf_counter()
        stream = self._take_stream()
        try:
            # The warmups also settle this stream's cuBLAS workspace before capture.
            capture = _Capture(self.runtime, self.device, shape, warmups=warmups, stream=stream)
        except torch.OutOfMemoryError:
            # Keep serving this shape eagerly, for good, instead of failing the request (or the launch).
            self.free_streams.append(stream)
            self.failed.add(shape)
            torch.cuda.empty_cache()
            return None
        except BaseException:
            self.free_streams.append(stream)
            raise
        finally:
            self.setup['capture_seconds'] += perf_counter() - started
        self.replays.setdefault(shape, 0)
        return capture

    def try_forecast(self, context, observed, horizon):
        """Match the padded [rows, width] input and horizon, or defer to eager execution."""
        with self.lock:
            if self.runtime is None:
                raise RuntimeError('Toto CUDA graph was not initialized by the forecast worker')
            rows, width = context.shape
            if self.dynamic:
                # Nearby shapes share a graph: left-pad with unobserved zeros, which the
                # runtime does up to a whole patch anyway, and repeat the last series.
                patch = self.runtime.model.config.patch_size
                shape = (rows, -(-width // patch) * patch, horizon)
                if self.dynamic_shape is not None:
                    shape = self.dynamic_shape(*shape)
                if shape[1] > width:
                    context = F.pad(context, (shape[1] - width, 0))
                    observed = F.pad(observed, (shape[1] - width, 0), value=False)
                if shape[0] > rows:
                    extra = shape[0] - rows
                    context = torch.cat([context, context[-1:].expand(extra, -1)])
                    observed = torch.cat([observed, observed[-1:].expand(extra, -1)])
            else:
                shape = (rows, width, horizon)
            if self.dynamic:
                idle = self.last_finished is None or self.clock() - self.last_finished >= DYNAMIC_GRAPH_IDLE_SECONDS
                capture = self._capture_dynamic(shape, idle)
            else:
                capture = self.captures.get(shape)
            if capture is None:
                self.fallbacks += 1
                return None
            output = capture.replay(context, observed)
            self.replays[shape] += 1
            self.last_finished = self.clock()
            if output.shape[0] > rows or output.shape[-1] > horizon:
                # Own compact storage instead of a view into the larger result.
                output = output[:rows, :, :horizon].clone()
            return output

    def finished(self):
        """Record the end of an eager call, so the next call can tell whether the worker was idle."""
        self.last_finished = self.clock()

    def snapshot(self):
        with self.lock:
            snapshot = {
                'mode': 'cuda-graph', 'shape': self.shape, 'setup': self.setup,
                'capture_attempts': self.capture_attempts, 'graph_replays': sum(self.replays.values()),
                'replays_by_shape': {'x'.join(map(str, k)): v for k, v in self.replays.items()},
                'fallbacks': self.fallbacks,
            }
            if self.dynamic:
                snapshot.update(dynamic=True, resident_graphs=len(self.captures), evictions=self.evictions,
                                failed_captures=len(self.failed), deferred_captures=self.deferred,
                                low_memory_skips=self.low_memory_skips, private_streams=self.streams_created,
                                startup_captures=self.startup_captures)
            return snapshot

    def _take_stream(self):
        if self.free_streams:
            return self.free_streams.pop()
        self.streams_created += 1
        return new_private_stream(self.device)

    def _close_capture(self, capture):
        # close synchronizes the capture's stream and destroys its graph (clearing this stream's
        # cuBLAS workspace) before the next capture reuses the stream.
        capture.close()
        if self.dynamic:
            self.free_streams.append(capture.stream)

    def close(self):
        with self.lock:
            for capture in self.captures.values():
                self._close_capture(capture)
            self.captures.clear()
