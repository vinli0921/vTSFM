"""Replay single Moirai decoder passes, so that forecasts of different shapes share CUDA graphs.

A forecast runs one pass per 64 points over its whole sequence: the first with one trajectory per
row, the others with nine. A pass depends only on the rows, the trajectories and the total number
of context and prediction patches. All splits of the same total therefore share a graph, and the
recursive passes of one forecast share it with each other.
"""

from contextlib import nullcontext
from threading import Lock
from time import perf_counter

import torch

from .admission import PATCH_SIZE
from .attention import fixed_attention
from .block_graph import _signature
from .forecast_graph import _convert
from .spec import DYNAMIC_GRAPH_FREE_BYTES, PASS_GRAPH_LIMIT, PASS_GRAPH_USES
from .stepping import LengthGroup, validate_decoder


class _PassCapture:
    """Own one decoder pass and the input buffers whose addresses it uses."""

    def __init__(self, model, inputs, pool, abandoned):
        # Keep one slice per zero-stride axis and expand it, as RecursiveBlockGraph does, so the
        # captured pass sees the strides of the eager call.
        self.staging, static = [], []
        for source in inputs:
            slices = tuple(slice(0, 1) if size > 1 and stride == 0 else slice(None)
                           for size, stride in zip(source.shape, source.stride(), strict=True))
            view = source[slices]
            buffer = torch.empty_strided(view.shape, source.stride(), dtype=source.dtype, device=source.device)
            buffer.copy_(view)
            self.staging.append((buffer, slices))
            static.append(buffer.expand(source.shape))
        self.graph = torch.cuda.CUDAGraph()
        with fixed_attention(model, static) as self.tables:
            # torch.cuda.graph would also run the garbage collector and empty the allocator cache,
            # which costs more than the capture. Earlier passes ran on this stream.
            try:
                self.graph.capture_begin(pool=pool)
                try:
                    self.output = model(*static, training_mode=False)
                finally:
                    self.graph.capture_end()
            except BaseException:
                # Destroying even a failed capture clears the stream's cuBLAS workspaces, which the
                # resident graphs still use, so keep it until all graphs close.
                abandoned.append(self.graph)
                raise

    def replay(self, inputs):
        """Return the pass output. The next replay of any graph in the pool may overwrite it."""
        for source, (buffer, slices) in zip(inputs, self.staging, strict=True):
            buffer.copy_(source[slices])
        self.graph.replay()
        return self.output

    def close(self):
        self.graph.reset()


class MoiraiPassGraph:
    """Run whole forecasts pass by pass and replay the passes whose shape repeats.

    All captures and replays use one stream and one memory pool. Graphs are never evicted:
    destroying one clears the cuBLAS workspaces PyTorch caches for the stream, which the other
    graphs still use. Once the limit is reached, other shapes stay eager.
    """

    mode = 'pass'

    def __init__(self, *, limit=PASS_GRAPH_LIMIT, capture_type=_PassCapture, convert=_convert):
        self.lock = Lock()
        self.limit = limit
        # Tests replace the capture and the conversion.
        self.capture_type, self.convert = capture_type, convert
        self.runtime = self.device = self.stream = self.pool = self.quantiles = self.setup = None
        self.graphs, self.uses, self.failed, self.abandoned = {}, {}, set(), []
        self.calls = self.replays = self.capture_attempts = self.low_memory_skips = 0
        self.forecasts = self.fallbacks = self.fallback_rows = 0

    @torch.inference_mode()
    def warm(self, runtime):
        with self.lock:
            if self.runtime is not None:
                return
            parameter = next(runtime.model.parameters())
            if (parameter.device.type != 'cuda' or parameter.dtype != torch.float32 or runtime.precision != 'fp32'
                    or torch.backends.cuda.matmul.allow_tf32):
                raise ValueError('Moirai pass replay requires CUDA FP32')
            validate_decoder(runtime.model)
            self.runtime, self.device = runtime, parameter.device
            self.stream = torch.cuda.Stream(device=self.device)
            self.pool = torch.cuda.graph_pool_handle()
            self.setup = {'seconds': 0.0, 'capture_seconds': 0.0}

    def _predict(self, inputs, later):
        """Run one pass. ``later`` counts the remaining passes of this forecast in the same shape."""
        self.calls += 1
        key = _signature(inputs)
        graph = self.graphs.get(key)
        if graph is None:
            uses = self.uses[key] = self.uses.get(key, 0) + 1
            if uses - 1 + later >= PASS_GRAPH_USES and key not in self.failed and len(self.graphs) < self.limit:
                graph = self._capture(key, inputs)
        if graph is None:
            return self.runtime.model(*inputs, training_mode=False)
        self.replays += 1
        return graph.replay(inputs)

    def _capture(self, key, inputs):
        if torch.cuda.mem_get_info(self.device)[0] < DYNAMIC_GRAPH_FREE_BYTES:
            self.low_memory_skips += 1
            return None
        self.capture_attempts += 1
        started = perf_counter()
        try:
            graph = self.graphs[key] = self.capture_type(self.runtime.model, inputs, self.pool, self.abandoned)
        except torch.OutOfMemoryError:
            # Keep this shape eager, for good, instead of failing the request.
            self.failed.add(key)
            torch.cuda.empty_cache()
            return None
        finally:
            self.setup['capture_seconds'] += perf_counter() - started
        return graph

    def try_forecast(self, context, lengths, horizon):
        """Return [rows, 9, horizon], or None for histories of different lengths."""
        with self.lock:
            if self.runtime is None:
                raise RuntimeError('Moirai pass graphs were not initialized by the forecast worker')
            rows, width = context.shape
            if any(n != width for n in lengths):
                self.fallbacks += 1
                self.fallback_rows += rows
                return None
            self.forecasts += 1
            caller = torch.cuda.current_stream(self.device) if self.stream is not None else None
            if caller is not None:
                self.stream.wait_stream(caller)
                context.record_stream(self.stream)
            with nullcontext() if caller is None else torch.cuda.stream(self.stream):
                output = self._forecast(context, horizon)
            if caller is not None:
                caller.wait_stream(self.stream)
                output.record_stream(caller)
            return output

    def _forecast(self, context, horizon):
        model = self.runtime.model
        rows, width = context.shape
        inputs = self.convert(self.runtime, context, horizon)
        if self.quantiles is None:
            self.quantiles = context.new_tensor(model.quantile_levels)
        patches = -(-horizon // PATCH_SIZE)
        output = context.new_empty((rows, patches, len(self.quantiles), PATCH_SIZE))
        group = LengthGroup(tuple(range(rows)), -(-width // PATCH_SIZE), patches, inputs, output)
        rounds = -(-patches // model.num_predict_token)
        for i in range(rounds):
            # The first pass has one trajectory per row, so it shares no graph with the others.
            predictions = self._predict(group.inputs, rounds - 1 - i if i else 0)
            group.advance(model, i, self.quantiles, predictions)
        return output.transpose(1, 2).flatten(2)[..., :horizon].clone(memory_format=torch.contiguous_format)

    def snapshot(self):
        """Count passes, not forecasts, as calls and replays."""
        with self.lock:
            return {
                'mode': 'cuda-graph', 'unit': 'pass', 'shape': None, 'dynamic': True, 'setup': self.setup,
                'calls': self.calls, 'graph_replays': self.replays, 'forecasts': self.forecasts,
                'fallbacks': self.fallbacks, 'fallback_rows': self.fallback_rows,
                'capture_attempts': self.capture_attempts, 'failed_captures': len(self.failed),
                'low_memory_skips': self.low_memory_skips, 'resident_graphs': len(self.graphs),
                'pass_shapes': len(self.uses), 'evictions': 0,
            }

    def close(self):
        with self.lock:
            if self.stream is not None:
                self.stream.synchronize()
            for graph in self.graphs.values():
                graph.close()
            self.graphs.clear()
            self.abandoned.clear()
