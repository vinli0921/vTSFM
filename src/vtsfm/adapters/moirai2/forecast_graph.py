"""Capture one complete Moirai forecast with fixed univariate inputs."""

from threading import Lock
from time import perf_counter

import torch

from .admission import PATCH_SIZE
from .attention import fixed_attention
from .spec import FORECAST_GRAPH_SHAPE
from .stepping import LengthGroup, validate_decoder


def _decode(model, inputs, quantiles):
    rows, width, horizon = FORECAST_GRAPH_SHAPE
    patches = horizon // PATCH_SIZE
    output = inputs[0].new_empty((rows, patches, len(quantiles), PATCH_SIZE))
    group = LengthGroup(tuple(range(rows)), width // PATCH_SIZE, patches, inputs, output)
    for i in range(0, patches, model.num_predict_token):
        group.advance(model, i // model.num_predict_token, quantiles)
    return output.transpose(1, 2).flatten(2)


class MoiraiForecastGraph:
    def __init__(self):
        self.lock = Lock()
        self.graph = self.setup = None
        self.capture_attempts = self.graph_replays = self.fallbacks = 0

    @torch.inference_mode()
    def warm(self, runtime):
        """Prepare static IDs and masks, then capture both rounds and the quantile reduction."""
        with self.lock:
            if self.graph is not None:
                return
            model = runtime.model
            parameter = next(model.parameters())
            device = parameter.device
            if (device.type != 'cuda' or parameter.dtype != torch.float32 or runtime.precision != 'fp32'
                    or runtime.attention_mode != 'univariate' or torch.backends.cuda.matmul.allow_tf32):
                raise ValueError('Moirai whole-forecast replay requires CUDA FP32 and univariate attention')
            validate_decoder(model)
            with torch.cuda.device(device):
                self._capture(runtime, device)

    def _capture(self, runtime, device):
        self.capture_attempts += 1
        started = perf_counter()
        free, _ = torch.cuda.mem_get_info(device)
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        rows, width, horizon = FORECAST_GRAPH_SHAPE
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            runner = runtime._forecast_runner((width, horizon, device), runtime._cached_runner)
            history = torch.zeros((rows, width, 1), device=device, dtype=torch.float32)
            inputs = runner._convert(PATCH_SIZE, history, torch.ones_like(history, dtype=torch.bool),
                                     torch.zeros((rows, width), device=device, dtype=torch.bool))
            quantiles = history.new_tensor(runtime.model.quantile_levels)
            for _ in range(3):
                _decode(runtime.model, inputs, quantiles)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with fixed_attention(runtime.model, inputs) as tables:
                with torch.cuda.graph(graph, stream=stream):
                    output = _decode(runtime.model, inputs, quantiles)
            stream.synchronize()

        # Keep all captured addresses alive even when an eager request evicts the runner.
        self.inputs, self.quantiles, self.tables = inputs, quantiles, tables
        self.device, self.stream, self.output = device, stream, output
        self.setup = {
            'seconds': perf_counter() - started,
            'free_bytes_before': free,
            'allocated_delta_bytes': torch.cuda.memory_allocated(device) - allocated,
            'reserved_delta_bytes': torch.cuda.memory_reserved(device) - reserved,
        }
        self.graph = graph

    def try_forecast(self, context, lengths, horizon):
        """Replay only for complete histories. Other requests use the native decoder."""
        with self.lock:
            if (*context.shape, horizon) != FORECAST_GRAPH_SHAPE or any(n != context.size(1) for n in lengths):
                self.fallbacks += 1
                return None
            if self.graph is None:
                raise RuntimeError('Moirai CUDA graph was not initialized by the forecast worker')
            if context.device != self.device or context.dtype != torch.float32:
                raise ValueError('Moirai CUDA graph requires FP32 histories on the capture device')
            caller = torch.cuda.current_stream(self.device)
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                context.record_stream(self.stream)
                # The decoder clones the targets before writing the recursive predictions.
                self.inputs[0][:, :context.size(1) // PATCH_SIZE].copy_(context.unflatten(1, (-1, PATCH_SIZE)))
                self.graph.replay()
                output = self.output.clone()
            caller.wait_stream(self.stream)
            output.record_stream(caller)
            self.graph_replays += 1
            return output

    def snapshot(self):
        with self.lock:
            return {
                'mode': 'cuda-graph', 'shape': FORECAST_GRAPH_SHAPE, 'setup': self.setup,
                'calls': self.graph_replays + self.fallbacks, 'capture_attempts': self.capture_attempts,
                'graph_replays': self.graph_replays, 'fallbacks': self.fallbacks,
            }

    def close(self):
        with self.lock:
            if self.graph is not None:
                self.stream.synchronize()
                self.graph.reset()
                self.graph = self.inputs = self.quantiles = self.tables = self.output = None
