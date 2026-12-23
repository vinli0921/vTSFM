"""Tensor forecasting around the official Toto 2 decoder."""

from dataclasses import replace
import os

import torch
from torch.nn import functional as F
from toto2 import Toto2Model
from toto2.configuration import Toto2ModelConfig

from vtsfm.execution import ExecutionResult, PreparedBatch
from vtsfm.precision import configure_precision
from vtsfm.compilation import compile_core, compile_method, execution_mode

from . import fast_scaling
from .graph_config import GRAPH_SHAPE_ENV
from .spec import (
    DECODE_BLOCK_SIZE, FORECAST_SETTINGS, MODEL_ID, MODEL_REVISION, TOTO2, compile_scope, unit_scaling_mode,
)


# Experimental (#145): run linear layers once per request in a shared call.
REQUEST_SPLIT_ENV = 'VTSFM_TOTO_REQUEST_SPLIT'


class TotoRuntime:
    def __init__(self, config):
        self.unit_scaling_mode = unit_scaling_mode(os.environ)
        mode = execution_mode()
        scope = compile_scope(os.environ, mode, os.environ.get('VTSFM_PRECISION'))
        self.precision = configure_precision('toto2', 'fp32' if scope == 'whole' else None)
        self.model = Toto2Model(Toto2ModelConfig(**config))
        if self.precision == 'bf16':
            from dd_unit_scaling import RMSNorm
            from toto2.model import RotaryProjection, SelfAttention
            from .precision import prepare_native_bf16

            self._precision_handles = prepare_native_bf16(
                self.model, RMSNorm, RotaryProjection, attention_type=SelfAttention)
        else:
            # Match the native CPU rotary tables for FP32 and TF32. CUDA
            # sine and cosine values can differ by one ulp (#85).
            from toto2.model import RotaryProjection
            from .precision import prepare_native_rotary_tables

            prepare_native_rotary_tables(self.model, RotaryProjection)
        # Set VTSFM_TOTO_FAST_UNIT_SCALING=0 to keep the native autograd wrappers (#74).
        self.fixed_forecast = None
        self.fast_unit_scaling = self.unit_scaling_mode != '0'
        if self.fast_unit_scaling:
            installed = fast_scaling.install()
            if (GRAPH_SHAPE_ENV in os.environ
                    and set(installed) != set(fast_scaling.PINNED_SCALE_SOURCES)):
                raise ValueError('Toto CUDA graphs require both pinned unit-scaling sources')
        self.request_split = None
        if os.environ.get(REQUEST_SPLIT_ENV, '0') == '1':
            if mode != 'eager' or GRAPH_SHAPE_ENV in os.environ:
                raise ValueError(f'{REQUEST_SPLIT_ENV}=1 requires eager execution without CUDA graphs')
            from vtsfm.adapters.request_split import RequestSplitLinear

            self.request_split = RequestSplitLinear(self.model)
        if scope == 'whole':
            # Both single and fused calls share mask preparation and recursive decoding.
            compile_method(self, '_forecast')
        elif mode == 'compile':
            compile_model(self.model)

    @torch.inference_mode()
    def forecast(self, context, horizon):
        """Forecast independent histories and return [rows, 9, horizon] on the model device.

        Supply FP32 histories of shape [rows, width] with NaN padding on the left.
        """
        context = context.to(device=next(self.model.parameters()).device, dtype=torch.float32)
        return self._run_forecast(context, torch.isfinite(context), horizon)

    @torch.inference_mode()
    def execute(self, batch: PreparedBatch) -> ExecutionResult:
        """Forecast independent rows in one call on the model device.

        The result contains [rows, requested quantiles, horizon] values
        in the original row order.
        """
        key = batch.plan.key
        if (key.adapter, key.model_id, key.model_revision) != (TOTO2.name, MODEL_ID, MODEL_REVISION):
            raise ValueError('Batch key does not match the Toto checkpoint')
        capabilities = TOTO2.execution_capabilities
        capabilities.validate_key(key)
        # Opt-in context fusion prepares ragged batches; masks below keep rows independent.
        if replace(batch.requests[0].capabilities, supports_ragged_batching=False) != capabilities:
            raise ValueError('Prepared batch must use the Toto execution capabilities')
        # A group with multiple rows lets variate attention mix independent series.
        if any(size != 1 for request in batch.requests for size in request.metadata.group_sizes):
            raise ValueError('Toto execution requires independent single-row groups')
        if batch.requests[0].context.device != next(self.model.parameters()).device:
            raise ValueError('Prepared Toto inputs must be on the model device')

        # Remove extra left padding to match the width of the isolated forecast.
        length = max(n for request in batch.requests for n in request.context_lengths)
        context = torch.cat([request.context[:, -length:] for request in batch.requests])
        observed = torch.cat([request.observed_mask[:, -length:] for request in batch.requests])
        if not torch.isfinite(context[observed]).all():
            raise ValueError('Observed Toto history values must be finite')

        if self.request_split is not None and len(batch.requests) > 1:
            # Experimental: each request's linear layers see its own row count, so a
            # shared call rounds like the same request alone in TF32 and BF16 too (#145).
            with self.request_split.rows(len(request.context_lengths) for request in batch.requests):
                quantiles = self._run_forecast(context, observed, key.prediction_length)
        else:
            quantiles = self._run_forecast(context, observed, key.prediction_length)
        channels = [FORECAST_SETTINGS.quantiles.index(level) for level in key.quantile_levels]
        return ExecutionResult(batch, quantiles[:, channels])

    def _run_forecast(self, context, observed, horizon):
        if self.fixed_forecast is not None:
            output = self.fixed_forecast.try_forecast(context, observed, horizon)
            if output is not None:
                return output
            output = self._forecast(context, observed, horizon)
            finished = getattr(self.fixed_forecast, 'finished', None)
            if finished is not None:
                finished()
            return output
        return self._forecast(context, observed, horizon)

    def _forecast(self, context, observed, horizon):
        """Run Toto on [rows, width] values and a mask on the model device.

        Return a compact [rows, 9, horizon] tensor.
        """
        inputs = self._forecast_inputs(context, observed)
        with fast_scaling.fast_unit_scaling(self.fast_unit_scaling, mode=self.unit_scaling_mode):
            quantiles = self.model.forecast(inputs, horizon=horizon, decode_block_size=DECODE_BLOCK_SIZE)
        return _forecast_output(quantiles)

    def _forecast_inputs(self, context, observed):
        left = -context.shape[-1] % self.model.config.patch_size
        # Match native nan_to_num by setting unobserved values to zero.
        # Toto treats the final context patch as observed, including any padding.
        target = F.pad(context.masked_fill(~observed, 0), (left, 0))
        mask = F.pad(observed, (left, 0), value=False)
        # One variate per batch element keeps every row an independent series.
        return {'target': target.unsqueeze(1), 'target_mask': mask.unsqueeze(1),
                'series_ids': torch.zeros((len(target), 1), dtype=torch.long, device=target.device)}


def _forecast_output(quantiles):
    # Convert [9, rows, variates, horizon] to [rows, 9, horizon]. Copy even
    # a contiguous slice so the FP32 result retains only the requested horizon.
    return quantiles[:, :, 0, :].permute(1, 0, 2).to(
        dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)


def compile_model(model):
    """Compile the transformer and preserve native unit scaling and attention arithmetic."""
    from dd_unit_scaling import RMSNorm
    from toto2.model import GatedLinearUnitFeedForwardNetwork, SelfAttention

    native_calls = [(module, 'forward') for module in model.transformer.modules()
                    if isinstance(module, (RMSNorm, SelfAttention, GatedLinearUnitFeedForwardNetwork))]
    changed_layers = []
    try:
        if any(parameter.dtype in (torch.bfloat16, torch.float16)
               for parameter in model.transformer.parameters()):
            for layer in model.transformer.layers:
                original, local = layer.forward, 'forward' in vars(layer)
                layer.forward = _native_residual_forward(layer)
                changed_layers.append((layer, original, local))
        compile_core(model.transformer, native_calls)
    except BaseException:
        for layer, original, local in reversed(changed_layers):
            if local:
                layer.forward = original
            else:
                del layer.forward
        raise


def _native_residual_forward(layer):
    # Derived from Datadog Toto's SelfAttentionTransformerLayer.forward,
    # Copyright 2026 Datadog, Inc., Apache-2.0 (pinned upstream in spec.py).
    # Keep residual_add native because fusion changes BF16 rounding.
    from dd_unit_scaling import functional as U

    residual_add = torch.compiler.disable(U.residual_add, recursive=True)

    def forward(x, seq_ids=None, **kwargs):
        x, skip = U.residual_split(x, layer.attn_tau)
        x = layer.attn(layer.norm1(x), seq_ids, **kwargs)
        x = residual_add(layer.attn_resid_dropout(x), skip, layer.attn_tau)

        x, skip = U.residual_split(x, layer.mlp_tau)
        x = layer.ffn(layer.norm2(x))
        return residual_add(layer.mlp_resid_dropout(x), skip, layer.mlp_tau)

    return forward
