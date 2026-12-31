"""Replay complete Moirai forecasts for a bounded set of input shapes."""

from threading import Lock
from time import perf_counter

import torch

from .admission import PATCH_SIZE
from .attention import fixed_attention
from .spec import (
    DYNAMIC_GRAPH_BUSY_HITS, DYNAMIC_GRAPH_FREE_BYTES, DYNAMIC_GRAPH_HITS, DYNAMIC_GRAPH_IDLE_SECONDS,
    DYNAMIC_GRAPH_LIMIT, FORECAST_GRAPH_SHAPE, GRAPH_SHAPES,
)
from .stepping import LengthGroup, validate_decoder


def _decode(model, inputs, quantiles, shape):
    rows, width, horizon = shape
    patches = horizon // PATCH_SIZE
    output = inputs[0].new_empty((rows, patches, len(quantiles), PATCH_SIZE))
    group = LengthGroup(tuple(range(rows)), width // PATCH_SIZE, patches, inputs, output)
    for i in range(0, patches, model.num_predict_token):
        group.advance(model, i // model.num_predict_token, quantiles)
    return output.transpose(1, 2).flatten(2)


def _convert(runtime, context, horizon):
    """Return the six native input tensors of fully observed [rows, width] histories."""
    runner = runtime._forecast_runner((context.size(1), horizon, context.device), runtime._cached_runner)
    history = context.unsqueeze(-1)
    return runner._convert(PATCH_SIZE, history, torch.ones_like(history, dtype=torch.bool),
                           torch.zeros(context.shape, device=context.device, dtype=torch.bool))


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
    """Keep tensor addresses alive even if the worker evicts a forecast wrapper."""

    def __init__(self, runtime, device, shape, warmups=3, stream=None):
        rows, width, horizon = shape
        # The dynamic cache passes a private stream per live capture (see new_private_stream).
        stream = torch.cuda.Stream(device=device) if stream is None else stream
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            runner = runtime._forecast_runner((width, horizon, device), runtime._cached_runner)
            history = torch.zeros((rows, width, 1), device=device, dtype=torch.float32)
            inputs = runner._convert(PATCH_SIZE, history, torch.ones_like(history, dtype=torch.bool),
                                     torch.zeros((rows, width), device=device, dtype=torch.bool))
            quantiles = history.new_tensor(runtime.model.quantile_levels)
            for _ in range(warmups):
                _decode(runtime.model, inputs, quantiles, shape)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with fixed_attention(runtime.model, inputs) as tables:
                with torch.cuda.graph(graph, stream=stream):
                    output = _decode(runtime.model, inputs, quantiles, shape)
            stream.synchronize()

        self.inputs, self.quantiles, self.tables = inputs, quantiles, tables
        self.device, self.stream, self.output = device, stream, output
        self.graph = graph

    def replay(self, context, inputs=None):
        """Replay with [rows, width] histories, or with the native inputs of a narrower call.

        ``inputs`` are the six tensors that the native conversion builds for a
        call in the same patch counts as this capture. Its masks mark the
        partial first patch, so all six replace the captured inputs.
        """
        if context.device != self.device or context.dtype != torch.float32:
            raise ValueError('Moirai CUDA graph requires FP32 histories on the capture device')
        if inputs is not None and (len(inputs) != len(self.inputs) or any(
                new.shape != old.shape or new.dtype != old.dtype for new, old in zip(inputs, self.inputs))):
            raise ValueError('Moirai CUDA graph inputs must match the captured patch counts')
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            if inputs is None:
                context.record_stream(self.stream)
                # The decoder clones the targets before writing recursive predictions.
                self.inputs[0][:, :context.size(1) // PATCH_SIZE].copy_(context.unflatten(1, (-1, PATCH_SIZE)))
            else:
                for new, old in zip(inputs, self.inputs):
                    new.record_stream(self.stream)
                    old.copy_(new)
            self.graph.replay()
            output = self.output.clone()
        caller.wait_stream(self.stream)
        output.record_stream(caller)
        return output

    def close(self):
        self.stream.synchronize()
        self.graph.reset()


class MoiraiForecastGraph:
    """Replay captured whole forecasts; other call shapes run eagerly.

    'fixed', 'mixed' and 'fused' capture their shapes at worker startup.
    'dynamic' (experimental) captures a call shape (rows, context patches,
    horizon patches) after DYNAMIC_GRAPH_HITS eager calls, inside the request that triggers it,
    and keeps the `limit` most recently used graphs.
    """

    def __init__(self, *, mode='fixed', limit=DYNAMIC_GRAPH_LIMIT, clock=perf_counter, capture_type=None,
                 convert=_convert, warm_shapes=()):
        self.lock = Lock()
        self.mode = mode
        self.dynamic = mode == 'dynamic'
        self.limit, self.clock = limit, clock
        # Dynamic mode only: shapes to capture at startup, most useful first (the last is evicted first).
        if warm_shapes and mode != 'dynamic':
            raise ValueError('Moirai startup graph shapes require the dynamic graph mode')
        if len(warm_shapes) > limit:
            raise ValueError(f'{len(warm_shapes)} startup graph shapes exceed the graph limit {limit}')
        self.warm_shapes = tuple(warm_shapes)
        self.startup_captures = 0
        # Tests replace the capture.
        self.capture_type = capture_type or _Capture
        self.convert = convert
        self.runtime = self.device = self.last_finished = None
        # Each live dynamic capture has a private stream; closed captures return theirs here.
        # Tests replace new_stream.
        self.new_stream, self.free_streams, self.streams_created = new_private_stream, [], 0
        self.hits, self.failed = {}, set()
        self.evictions = self.deferred = self.low_memory_skips = 0
        self.replays = dict.fromkeys(GRAPH_SHAPES[mode], 0)
        self.captures = {}
        self.setup = None
        self.capture_attempts = self.fallbacks = self.fallback_rows = 0

    @torch.inference_mode()
    def warm(self, runtime):
        """Capture all supported shapes before the worker accepts requests."""
        with self.lock:
            if self.captures or self.runtime is not None:
                return
            parameter = next(runtime.model.parameters())
            device = parameter.device
            modes = ('univariate', 'upstream') if self.mode in ('mixed', 'dynamic') else ('univariate',)
            if (device.type != 'cuda' or parameter.dtype != torch.float32 or runtime.precision != 'fp32'
                    or runtime.attention_mode not in modes or torch.backends.cuda.matmul.allow_tf32):
                raise ValueError('Moirai whole-forecast replay requires CUDA FP32 and a supported attention mode')
            validate_decoder(runtime.model)
            if self.dynamic:
                self.runtime, self.device = runtime, device
                self.setup = {'seconds': 0.0, 'capture_seconds': 0.0}
                self._capture_startup_shapes()
                return
            with torch.cuda.device(device):
                started = perf_counter()
                free, _ = torch.cuda.mem_get_info(device)
                allocated = torch.cuda.memory_allocated(device)
                reserved = torch.cuda.memory_reserved(device)
                try:
                    for shape in self.replays:
                        self.capture_attempts += 1
                        self.captures[shape] = _Capture(runtime, device, shape)
                except BaseException:
                    self._release()
                    raise
                self.setup = {
                    'seconds': perf_counter() - started,
                    'free_bytes_before': free,
                    'allocated_delta_bytes': torch.cuda.memory_allocated(device) - allocated,
                    'reserved_delta_bytes': torch.cuda.memory_reserved(device) - reserved,
                }

    def _capture_dynamic(self, shape):
        """Return a capture for this shape, or None while it should run eagerly."""
        capture = self.captures.pop(shape, None)
        if capture is None:
            self.hits[shape] = self.hits.get(shape, 0) + 1
            if shape in self.failed or self.hits[shape] <= DYNAMIC_GRAPH_HITS:
                return None
            idle = self.last_finished is None or self.clock() - self.last_finished >= DYNAMIC_GRAPH_IDLE_SECONDS
            if not idle and self.hits[shape] <= DYNAMIC_GRAPH_BUSY_HITS:
                # Requests are waiting behind this call; capture this shape later.
                self.deferred += 1
                return None
            if len(self.captures) >= self.limit and self.hits[shape] <= DYNAMIC_GRAPH_BUSY_HITS:
                # A full cache evicts only for a shape that keeps coming back, so a
                # trace with more shapes than the limit does not churn captures.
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
                # An evicted shape needs DYNAMIC_GRAPH_HITS eager calls again.
                self.hits.pop(oldest, None)
                self.evictions += 1
            # The shape already ran eagerly, so one pass on the capture stream settles its
            # allocations. The capture delays this request.
            capture = self._new_capture(shape, warmups=1)
            if capture is None:
                return None
        self.captures[shape] = capture
        return capture

    def try_forecast(self, context, lengths, horizon):
        """Return None for padded histories or shapes outside the captured set."""
        shape = (*context.shape, horizon)
        inputs = None
        with self.lock:
            if self.dynamic:
                if self.runtime is None:
                    raise RuntimeError('Moirai CUDA graph was not initialized by the forecast worker')
                # Calls in the same patch counts share a graph: the native conversion
                # pads a partial first patch inside its token and predicts whole patches.
                rows, width = context.shape
                shape = (rows, -(-width // PATCH_SIZE) * PATCH_SIZE, -(-horizon // PATCH_SIZE) * PATCH_SIZE)
                capture = None
                if all(n == width for n in lengths):
                    capture = self._capture_dynamic(shape)
                if capture is not None:
                    # Copy all six native inputs on every replay, on the grid too: an
                    # earlier off-grid call left its partial-patch masks in the buffers.
                    inputs = self.convert(self.runtime, context, horizon)
            elif shape not in self.replays or any(n != context.size(1) for n in lengths):
                capture = None
            elif not self.captures:
                raise RuntimeError('Moirai CUDA graph was not initialized by the forecast worker')
            else:
                capture = self.captures[shape]
            if capture is None:
                self.fallbacks += 1
                self.fallback_rows += context.size(0)
                return None
            output = capture.replay(context) if inputs is None else capture.replay(context, inputs)
            self.replays[shape] += 1
            self.last_finished = self.clock()
            if output.shape[-1] > horizon:
                # Own compact storage instead of a view into the longer result.
                output = output[..., :horizon].clone()
            return output

    def finished(self):
        """Record the end of an eager call, so the next call can tell whether the worker was idle."""
        self.last_finished = self.clock()

    def snapshot(self):
        with self.lock:
            replays = sum(self.replays.values())
            snapshot = {
                'mode': 'cuda-graph', 'shape': FORECAST_GRAPH_SHAPE if self.mode == 'fixed' else None, 'setup': self.setup,
                'calls': replays + self.fallbacks, 'capture_attempts': self.capture_attempts,
                'graph_replays': replays, 'fallbacks': self.fallbacks, 'fallback_rows': self.fallback_rows,
                'replays_by_shape': {'x'.join(map(str, k)): v for k, v in self.replays.items()},
            }
            if self.dynamic:
                snapshot.update(dynamic=True, resident_graphs=len(self.captures), evictions=self.evictions,
                                failed_captures=len(self.failed), deferred_captures=self.deferred,
                                low_memory_skips=self.low_memory_skips, private_streams=self.streams_created,
                                startup_captures=self.startup_captures)
            return snapshot

    def _capture_startup_shapes(self):
        """Capture the listed shapes before the worker is ready, in order; the last listed is evicted first."""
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
            self._release()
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
            capture = self.capture_type(self.runtime, self.device, shape, warmups=warmups, stream=stream)
        except torch.OutOfMemoryError:
            # Keep serving this shape eagerly instead of failing the request (or the launch).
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

    def _take_stream(self):
        if self.free_streams:
            return self.free_streams.pop()
        self.streams_created += 1
        return self.new_stream(self.device)

    def _close_capture(self, capture):
        # close synchronizes the capture's stream and destroys its graph (clearing this stream's
        # cuBLAS workspace) before the next capture reuses the stream.
        capture.close()
        if self.dynamic:
            self.free_streams.append(capture.stream)

    def _release(self):
        for capture in self.captures.values():
            self._close_capture(capture)
        self.captures.clear()

    def close(self):
        with self.lock:
            self._release()
