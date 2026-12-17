"""Replay complete Moirai forecasts for a bounded set of input shapes."""

from threading import Lock
from time import perf_counter

import torch

from .admission import PATCH_SIZE
from .attention import fixed_attention
from .spec import FORECAST_GRAPH_SHAPE, MIXED_GRAPH_SHAPES
from .stepping import LengthGroup, validate_decoder


def _decode(model, inputs, quantiles, shape):
    rows, width, horizon = shape
    patches = horizon // PATCH_SIZE
    output = inputs[0].new_empty((rows, patches, len(quantiles), PATCH_SIZE))
    group = LengthGroup(tuple(range(rows)), width // PATCH_SIZE, patches, inputs, output)
    for i in range(0, patches, model.num_predict_token):
        group.advance(model, i // model.num_predict_token, quantiles)
    return output.transpose(1, 2).flatten(2)


class _Capture:
    """Keep tensor addresses alive even if the worker evicts a forecast wrapper."""

    def __init__(self, runtime, device, shape):
        rows, width, horizon = shape
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            runner = runtime._forecast_runner((width, horizon, device), runtime._cached_runner)
            history = torch.zeros((rows, width, 1), device=device, dtype=torch.float32)
            inputs = runner._convert(PATCH_SIZE, history, torch.ones_like(history, dtype=torch.bool),
                                     torch.zeros((rows, width), device=device, dtype=torch.bool))
            quantiles = history.new_tensor(runtime.model.quantile_levels)
            for _ in range(3):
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

    def replay(self, context):
        if context.device != self.device or context.dtype != torch.float32:
            raise ValueError('Moirai CUDA graph requires FP32 histories on the capture device')
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            context.record_stream(self.stream)
            # The decoder clones the targets before writing recursive predictions.
            self.inputs[0][:, :context.size(1) // PATCH_SIZE].copy_(context.unflatten(1, (-1, PATCH_SIZE)))
            self.graph.replay()
            output = self.output.clone()
        caller.wait_stream(self.stream)
        output.record_stream(caller)
        return output

    def close(self):
        self.stream.synchronize()
        self.graph.reset()


class MoiraiForecastGraph:
    def __init__(self, *, mixed=False):
        self.lock = Lock()
        self.mixed = mixed
        shapes = MIXED_GRAPH_SHAPES if mixed else (FORECAST_GRAPH_SHAPE,)
        self.replays = dict.fromkeys(shapes, 0)
        self.captures = {}
        self.setup = None
        self.capture_attempts = self.fallbacks = self.fallback_rows = 0

    @torch.inference_mode()
    def warm(self, runtime):
        """Capture all supported shapes before the worker accepts requests."""
        with self.lock:
            if self.captures:
                return
            parameter = next(runtime.model.parameters())
            device = parameter.device
            modes = ('univariate', 'upstream') if self.mixed else ('univariate',)
            if (device.type != 'cuda' or parameter.dtype != torch.float32 or runtime.precision != 'fp32'
                    or runtime.attention_mode not in modes or torch.backends.cuda.matmul.allow_tf32):
                raise ValueError('Moirai whole-forecast replay requires CUDA FP32 and a supported attention mode')
            validate_decoder(runtime.model)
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

    def try_forecast(self, context, lengths, horizon):
        """Return None for padded histories or shapes outside the captured set."""
        shape = (*context.shape, horizon)
        with self.lock:
            if shape not in self.replays or any(n != context.size(1) for n in lengths):
                self.fallbacks += 1
                self.fallback_rows += context.size(0)
                return None
            if not self.captures:
                raise RuntimeError('Moirai CUDA graph was not initialized by the forecast worker')
            output = self.captures[shape].replay(context)
            self.replays[shape] += 1
            return output

    def snapshot(self):
        with self.lock:
            replays = sum(self.replays.values())
            return {
                'mode': 'cuda-graph', 'shape': None if self.mixed else FORECAST_GRAPH_SHAPE, 'setup': self.setup,
                'calls': replays + self.fallbacks, 'capture_attempts': self.capture_attempts,
                'graph_replays': replays, 'fallbacks': self.fallbacks, 'fallback_rows': self.fallback_rows,
                'replays_by_shape': {'x'.join(map(str, k)): v for k, v in self.replays.items()},
            }

    def _release(self):
        for capture in self.captures.values():
            capture.close()
        self.captures.clear()

    def close(self):
        with self.lock:
            self._release()
