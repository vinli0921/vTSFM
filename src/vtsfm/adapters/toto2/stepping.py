"""Resumable native Toto 2 decoding for independent univariate requests."""

# The recurrence is adapted from Datadog Toto (Apache-2.0), pinned in spec.py.
from dataclasses import dataclass
import hashlib
import inspect
import os

import torch
from toto2 import Toto2Model
from toto2.model import KVCache

from vtsfm.compilation import execution_mode
from vtsfm.stepping import block_graph_enabled
from . import fast_scaling
from .admission import DEFAULT_LIMITS, forecast_cost
from .runtime import _forecast_output
from .spec import BLOCK_GRAPH_ENV, BLOCK_GRAPH_SHAPE, DECODE_BLOCK_SIZE, FORECAST_SETTINGS, PATCH_SIZE


_FORECAST_SHA256 = '21824ef22c5854350a068235a2141ca9d3316a28cbe1212fd2e5a8803b9853e7'
_BLOCK_PATCHES = DECODE_BLOCK_SIZE // PATCH_SIZE


@dataclass
class _DecodeState:
    target: torch.Tensor
    observed: torch.Tensor
    group_ids: torch.Tensor
    time_ids: torch.Tensor
    quantiles: torch.Tensor
    cache: KVCache
    cache_valid: torch.Tensor | None = None


@dataclass
class TotoBlockState:
    rows: int
    context_length: int
    horizon: int
    work: int
    inputs: dict | None
    graph_eligible: bool = False
    decode: _DecodeState | None = None
    output: torch.Tensor | None = None
    blocks_done: int = 0

    @property
    def bucket(self):
        # Preserve the native batch shape and a separate KV cache for each request.
        return (id(self),)

    @property
    def cache_position(self):
        return (self.decode.target.size(-1) // PATCH_SIZE
                - self.decode.quantiles.size(-2)) if self.decode is not None else None

    @property
    def cache_bytes(self):
        if self.decode is None:
            return 0
        return sum(t.numel() * t.element_size() for layer in self.decode.cache.cache_layers
                   for t in (layer.keys, layer.values))

    @property
    def tensor_bytes(self):
        tensors = list(self.inputs.values()) if self.inputs is not None else []
        if self.decode is not None:
            d = self.decode
            tensors.extend((d.target, d.observed, d.group_ids, d.time_ids, d.quantiles))
            tensors.extend(d.cache.buffers())
            if d.cache_valid is not None:
                tensors.append(d.cache_valid)
        if self.output is not None:
            tensors.append(self.output)
        return sum(t.numel() * t.element_size() for t in tensors)


class TotoStepper:
    block_size = DECODE_BLOCK_SIZE

    def __init__(self, runtime):
        if (runtime.precision != 'fp32' or execution_mode() != 'eager'
                or os.environ.get('NVIDIA_TF32_OVERRIDE') == '1' or torch.backends.cuda.matmul.allow_tf32):
            raise ValueError('Toto block mode requires eager FP32 with TF32 disabled')
        digest = hashlib.sha256(inspect.getsource(Toto2Model.forecast).encode()).hexdigest()
        if digest != _FORECAST_SHA256:
            raise RuntimeError('Toto forecast implementation changed; revalidate the pinned block recurrence')
        model = runtime.model
        if model.config.patch_size != PATCH_SIZE or tuple(model.output_head.knots) != FORECAST_SETTINGS.quantiles:
            raise ValueError('Toto block mode requires the pinned patch size and quantile head')
        self.runtime = runtime
        self.graph_enabled = block_graph_enabled(BLOCK_GRAPH_ENV)
        self.block_graph = None
        self.graph_fallback_calls = 0
        if self.graph_enabled and (runtime.unit_scaling_mode != 'stride-aware'
                or set(fast_scaling.install()) != set(fast_scaling.PINNED_SCALE_SOURCES)):
            raise ValueError('Toto block graph replay requires both pinned stride-aware unit-scaling shims')

    @torch.inference_mode()
    def initialize(self, context, horizon, *, context_lengths=None):
        """Prepare one request from FP32 histories of shape [rows, context] on the model device.

        Use NaN for left padding. Graph replay requires two full 512-point
        histories and a horizon of 1024 points.
        """
        if (context.ndim != 2 or context.dtype != torch.float32
                or context.device != next(self.runtime.model.parameters()).device):
            raise ValueError('Toto block input must be FP32 [rows, context] on the model device')
        rows, width = context.shape
        cost = forecast_cost(rows, width, horizon)
        DEFAULT_LIMITS.validate_request(cost)
        if context_lengths is not None:
            context_lengths = tuple(context_lengths)
            if len(context_lengths) != rows or any(type(n) is not int or not 1 <= n <= width for n in context_lengths):
                raise ValueError('Toto block lengths must match the numerical rows')
        observed = torch.isfinite(context)
        inputs = self.runtime._forecast_inputs(context, observed)
        eligible = (self.graph_enabled and context.is_cuda and (rows, width, horizon) == BLOCK_GRAPH_SHAPE
                    and (context_lengths == (width,) * rows if context_lengths is not None
                         else bool(observed.all())))
        return TotoBlockState(rows, width, horizon, cost.work_units, inputs, graph_eligible=eligible)

    @torch.inference_mode()
    def prefill(self, states):
        for state in states:
            if state.blocks_done or state.inputs is None:
                raise ValueError('Toto initial block requires a new request')
            with self._scaling():
                if state.horizon <= self.block_size:
                    self.graph_fallback_calls += int(self.graph_enabled)
                    raw = self.runtime.model.forecast(state.inputs, horizon=state.horizon,
                                                      decode_block_size=self.block_size)
                    state.output = _forecast_output(raw)
                else:
                    self._start_decode(state)
            state.inputs = None
            state.blocks_done = 1

    @torch.inference_mode()
    def advance(self, states):
        for state in states:
            if state.blocks_done != 1 or state.decode is None:
                raise ValueError('Toto continuation requires a live first-block cache')
            decode = state.decode
            with self._scaling():
                self._run_decode(state, decode, _BLOCK_PATCHES)
            state.output = _forecast_output(decode.quantiles.flatten(-2)[..., :state.horizon])
            state.decode = None
            state.blocks_done = 2

    def _scaling(self):
        return fast_scaling.fast_unit_scaling(self.runtime.fast_unit_scaling,
                                              mode=self.runtime.unit_scaling_mode)

    def _start_decode(self, state):
        model = self.runtime.model
        patches = (state.horizon + PATCH_SIZE - 1) // PATCH_SIZE
        initial = state.inputs['target'].size(-1) // PATCH_SIZE
        target, observed, series_ids, _ = model._prepare_forecast_inputs(state.inputs, patches)
        gids = series_ids.unsqueeze(-1).expand(-1, -1, max(initial + patches, 2 * _BLOCK_PATCHES)).clone()
        history_observed = observed[..., :initial * PATCH_SIZE].unflatten(-1, (-1, PATCH_SIZE))
        gids[..., :initial].masked_fill_(~history_observed.any(dim=-1), -1)
        time_ids = torch.arange(initial, initial + 2 * patches, device=target.device)
        quantiles = target.new_zeros((len(model.output_head.knots), *target.shape[:-1], patches, PATCH_SIZE))
        # The model resets its cache on reuse. Give each request a private
        # cache so another request can run before continuation.
        cache = KVCache(model.num_time_layers, max_size=initial + 2 * patches).to(target.device)
        decode = _DecodeState(target, observed, gids, time_ids, quantiles, cache)
        self._run_decode(state, decode, 0)
        state.decode = decode

    def _run_decode(self, state, decode, predicted):
        if state.graph_eligible and not self.runtime.model.training:
            if self.block_graph is None:
                from .block_graph import TotoBlockGraph

                self.block_graph = TotoBlockGraph(decode, self._decode_block, _BLOCK_PATCHES)
            if self.block_graph.supports(decode):
                if predicted == 0:
                    self.block_graph.run_prefill(decode)
                else:
                    self.block_graph.run_continuation(decode)
                return
        self.graph_fallback_calls += int(self.graph_enabled)
        self._decode_block(decode, predicted)

    def graph_snapshot(self):
        """Return total setup time and the replay count for each decode phase."""
        graph = self.block_graph
        return {'shape': BLOCK_GRAPH_SHAPE if self.graph_enabled else None,
                'capture_attempts': int(graph is not None),
                'setup_seconds': graph.setup_seconds if graph is not None else None,
                'prefill_replays': graph.prefill_replays if graph is not None else 0,
                'continuation_replays': graph.continuation_replays if graph is not None else 0,
                'replays': graph.replays if graph is not None else 0,
                'fallback_calls': self.graph_fallback_calls}

    def _decode_block(self, state, predicted):
        model = self.runtime.model
        patches = state.quantiles.size(-2)
        initial = state.target.size(-1) - patches * PATCH_SIZE
        block = min(_BLOCK_PATCHES, patches - predicted)
        start, end = initial + predicted * PATCH_SIZE, initial + (predicted + block) * PATCH_SIZE
        _, loc, scale = model.scaler(state.target, state.observed)
        raw = (state.target[..., initial:end] - loc[..., initial:end]) / scale[..., initial:end]
        scaled = torch.where(state.observed[..., initial:end], raw, torch.zeros_like(raw)).asinh()
        forecast = model._embed_patches(scaled[..., predicted * PATCH_SIZE:], state.observed[..., start:end], PATCH_SIZE)
        if predicted == 0:
            raw = (state.target[..., :initial] - loc[..., :initial]) / scale[..., :initial]
            context = torch.where(state.observed[..., :initial], raw, torch.zeros_like(raw)).asinh()
            prefix = model._embed_patches(context, state.observed[..., :initial], PATCH_SIZE)
            ids = None
            cache_len = 0
        else:
            median = scaled[..., :DECODE_BLOCK_SIZE]
            prefix = model._embed_patches(median, torch.ones_like(median, dtype=torch.bool), PATCH_SIZE)
            ids = state.time_ids[:_BLOCK_PATCHES + block]
            cache_len = initial // PATCH_SIZE

        combined = torch.cat((prefix, forecast), dim=-2)
        state.cache.ephemeral_len = block
        transformer = model.transformer
        previous_valid = getattr(transformer, '_cache_valid', None)
        if predicted:
            transformer._cache_valid = state.cache_valid
        try:
            output = transformer(
                combined, time_ids=ids, group_ids=state.group_ids[..., :combined.size(-2)],
                kv_cache=state.cache, kv_read_len=cache_len + combined.size(-2), has_missing_values=True)
            if not predicted:
                state.cache_valid = transformer._cache_valid
        finally:
            # Restore the transformer mask. Each suspended request keeps its
            # own mask while other requests run prefill.
            if previous_valid is None:
                vars(transformer).pop('_cache_valid', None)
            else:
                transformer._cache_valid = previous_valid
        selected = output[..., -(block + 1):-1, :]
        quantiles = model.output_head(selected, q=None)[..., ::model.config.num_output_patches, :]
        loc = loc[..., start:end].unflatten(-1, (-1, PATCH_SIZE))
        scale = scale[..., start:end].unflatten(-1, (-1, PATCH_SIZE))
        quantiles = model._clamp_nonfinite(quantiles.sinh() * scale + loc).sort(dim=0).values
        state.quantiles[..., predicted:predicted + block, :].copy_(quantiles)
        if predicted == 0:
            median = quantiles[model.output_head.knots.index(0.5)]
            state.target[..., start:end].copy_(median.flatten(-2))
            state.observed[..., start:end] = True

    def model_call_work(self, states):
        # Charge the full forecast cost in both turns to cover the retained cache.
        return sum(state.work for state in states)

    def complete(self, state):
        return state.blocks_done * self.block_size >= state.horizon

    def finalize(self, state):
        """Return the completed [rows, 9, horizon] forecast for one request."""
        if not self.complete(state) or state.output is None:
            raise ValueError('Cannot finalize an unfinished or released Toto forecast')
        return state.output

    def release(self, state):
        state.inputs = state.decode = state.output = None

    def close(self):
        graph, self.block_graph = self.block_graph, None
        if graph is not None:
            graph.close()
