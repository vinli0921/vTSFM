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
from . import fast_scaling
from .admission import DEFAULT_LIMITS, forecast_cost
from .runtime import _forecast_output
from .spec import DECODE_BLOCK_SIZE, FORECAST_SETTINGS, PATCH_SIZE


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


@dataclass
class TotoBlockState:
    rows: int
    context_length: int
    horizon: int
    work: int
    inputs: dict | None
    decode: _DecodeState | None = None
    output: torch.Tensor | None = None
    blocks_done: int = 0

    @property
    def bucket(self):
        # Keep native request batch geometry and a separate KV owner per request.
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

    @torch.inference_mode()
    def initialize(self, context, horizon, *, context_lengths=None):
        if (context.ndim != 2 or context.dtype != torch.float32
                or context.device != next(self.runtime.model.parameters()).device):
            raise ValueError('Toto block input must be FP32 [rows, context] on the model device')
        rows, width = context.shape
        cost = forecast_cost(rows, width, horizon)
        DEFAULT_LIMITS.validate_request(cost)
        observed = torch.isfinite(context)
        inputs = self.runtime._forecast_inputs(context, observed)
        return TotoBlockState(rows, width, horizon, cost.work_units, inputs)

    @torch.inference_mode()
    def prefill(self, states):
        for state in states:
            if state.blocks_done or state.inputs is None:
                raise ValueError('Toto initial block requires a new request')
            with self._scaling():
                if state.horizon <= self.block_size:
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
                self._decode_block(decode, _BLOCK_PATCHES)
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
        # The upstream convenience cache is stored on the model and reset on
        # reuse. A suspended request needs its own native cache instead.
        cache = KVCache(model.num_time_layers, max_size=initial + 2 * patches).to(target.device)
        decode = _DecodeState(target, observed, gids, time_ids, quantiles, cache)
        self._decode_block(decode, 0)
        state.decode = decode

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
        output = model.transformer(
            combined, time_ids=ids, group_ids=state.group_ids[..., :combined.size(-2)],
            kv_cache=state.cache, kv_read_len=cache_len + combined.size(-2), has_missing_values=True)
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
        # Count the whole request's conservative native cost for each active
        # owner, covering retained cache geometry across both scheduled calls.
        return sum(state.work for state in states)

    def complete(self, state):
        return state.blocks_done * self.block_size >= state.horizon

    def finalize(self, state):
        if not self.complete(state) or state.output is None:
            raise ValueError('Cannot finalize an unfinished or released Toto forecast')
        return state.output

    def release(self, state):
        state.inputs = state.decode = state.output = None
