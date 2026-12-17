"""FP32 CUDA graphs for Toto whole forecasts."""

from threading import Lock
from time import perf_counter

import torch

from .graph_config import FUSED_GRAPH_SHAPES
from .spec import DECODE_BLOCK_SIZE


class _Capture:
    """Own one graph and the buffers whose addresses it uses."""

    def __init__(self, runtime, device, shape):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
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
            for _ in range(3):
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
    def __init__(self, shape):
        self.shape = None if shape == 'fused' else shape
        self.replays = dict.fromkeys(FUSED_GRAPH_SHAPES if shape == 'fused' else (shape,), 0)
        self.lock = Lock()
        self.captures = {}
        self.setup = None
        self.fallbacks = self.capture_attempts = 0

    @torch.inference_mode()
    def warm(self, runtime):
        with self.lock:
            if self.captures:
                return
            parameter = next(runtime.model.parameters())
            device = parameter.device
            if device.type != 'cuda' or parameter.dtype != torch.float32:
                raise ValueError('Toto CUDA graph replay requires CUDA FP32 weights')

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
                self.setup = {
                    'seconds': perf_counter() - started,
                    'free_bytes_before': free_bytes,
                    'allocated_delta_bytes': torch.cuda.memory_allocated(device) - allocated_before,
                    'reserved_delta_bytes': torch.cuda.memory_reserved(device) - reserved_before,
                }

    def try_forecast(self, context, observed, horizon):
        """Match the padded [rows, width] input and horizon, or defer to eager execution."""
        with self.lock:
            shape = (*context.shape, horizon)
            if shape not in self.replays:
                self.fallbacks += 1
                return None
            if not self.captures:
                raise RuntimeError('Toto CUDA graph was not initialized by the forecast worker')
            output = self.captures[shape].replay(context, observed)
            self.replays[shape] += 1
            return output

    def snapshot(self):
        with self.lock:
            return {
                'mode': 'cuda-graph', 'shape': self.shape, 'setup': self.setup,
                'capture_attempts': self.capture_attempts, 'graph_replays': sum(self.replays.values()),
                'replays_by_shape': {'x'.join(map(str, k)): v for k, v in self.replays.items()},
                'fallbacks': self.fallbacks,
            }

    def close(self):
        with self.lock:
            for capture in self.captures.values():
                capture.close()
            self.captures.clear()
