"""Tensor forecasting around the official Moirai 2.0 recursive quantile decoder."""

import os
import sys

import torch
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

from vtsfm.compilation import compile_core, execution_mode
from vtsfm.execution import ExecutionResult, PreparedBatch
from vtsfm.precision import PRECISION_ENV, configure_precision
from vtsfm.stepping import CONTINUOUS_ENV

from .spec import FORECAST_SETTINGS, MIXED_GRAPH_HORIZON, MODEL_ID, MODEL_REVISION, MOIRAI2, resolve_attention_config


# Experimental (#151): run linear layers once per fused request.
REQUEST_SPLIT_ENV = 'VTSFM_MOIRAI_REQUEST_SPLIT'


class _InferenceMoiraiForecast(Moirai2Forecast):
    def save_hyperparameters(self, *args, **kwargs):
        # Pass the constructor frame directly so Lightning 2.6.6 collects the
        # same hyperparameters. Otherwise, inspect.currentframe() creates a
        # reference cycle that holds the caller's CUDA tensors until cyclic GC.
        if kwargs.get('frame') is None:
            kwargs['frame'] = sys._getframe(1)
        return super().save_hyperparameters(*args, **kwargs)


class MoiraiRuntime:
    def __init__(self, config):
        mode = execution_mode()
        self.attention_mode, precision = resolve_attention_config(
            mode, os.environ.get(PRECISION_ENV), continuous=os.environ.get(CONTINUOUS_ENV) == '1')
        self.precision = configure_precision(MOIRAI2.name, precision)
        self.model = Moirai2Module(**config)
        if self.precision == 'bf16':
            from .precision import prepare_native_bf16

            self._precision_handles = prepare_native_bf16(self.model)
        else:
            # Match the native CPU rotary tables for FP32 and TF32 (#85).
            from .precision import prepare_native_rotary_tables

            prepare_native_rotary_tables(self.model)
        if self.attention_mode == 'univariate':
            from .attention import install_univariate_attention

            install_univariate_attention(self.model)
        self.request_split = None
        if os.environ.get(REQUEST_SPLIT_ENV, '0') == '1':
            if mode != 'eager' or self.precision != 'fp32':
                raise ValueError(f'{REQUEST_SPLIT_ENV}=1 requires eager FP32 execution')
            from vtsfm.adapters.request_split import RequestSplitLinear

            self.request_split = RequestSplitLinear(self.model)
        if mode == 'compile':
            compile_model(self.model)
        # Store (key, runner, previous) together. Keep only (key, runner)
        # in the previous entry to limit the cache to two runners.
        self._cached_runner = None
        self.fixed_forecast = None

    @torch.inference_mode()
    def forecast(self, context, horizon):
        """Forecast independent histories and return [rows, 9, horizon] on the model device.

        Supply FP32 histories of shape [rows, width] with NaN padding on the left.
        """
        context = context.to(device=next(self.model.parameters()).device, dtype=torch.float32)
        observed = torch.isfinite(context)
        # Request parsing rejects non-finite targets, so NaN marks only left padding.
        # Match the native batch sizes even in FP32. Padding a shorter row can
        # change CUDA rounding in the other rows. Only lengths leave the GPU.
        if context.shape[0] == 1 and self.precision == 'fp32':
            lengths = [context.shape[1]]
        else:
            lengths = observed.sum(-1).tolist()
        return self._forecast_by_length(context, observed, ~observed, horizon, lengths)

    @torch.inference_mode()
    def execute(self, batch: PreparedBatch) -> ExecutionResult:
        """Forecast prepared rows on the model device.

        Group rows by history length. The result contains
        [rows, requested quantiles, horizon] values in the original row order.
        """
        key = batch.plan.key
        if (key.adapter, key.model_id, key.model_revision) != (MOIRAI2.name, MODEL_ID, MODEL_REVISION):
            raise ValueError('Batch key does not match the Moirai checkpoint')
        capabilities = MOIRAI2.execution_capabilities
        capabilities.validate_key(key)
        # Moirai capabilities exclude multivariate row groups.
        if batch.requests[0].capabilities != capabilities:
            raise ValueError('Prepared batch must use the Moirai execution capabilities')
        device = next(self.model.parameters()).device
        if batch.requests[0].context.device != device:
            raise ValueError('Prepared Moirai inputs must be on the model device')

        # Remove fully padded patches to reduce scaling and attention work.
        lengths = [n for request in batch.requests for n in request.context_lengths]
        width = max(lengths)
        context = torch.cat([request.context[:, -width:] for request in batch.requests])
        observed = torch.cat([request.observed_mask[:, -width:] for request in batch.requests])
        # Use history lengths to distinguish left padding from gaps in the data.
        starts = width - torch.tensor(lengths, device=device)
        padding = torch.arange(width, device=device) < starts.unsqueeze(-1)
        # Reject gaps because this path omits the causal mean imputation in
        # upstream predict. Only the scalar check synchronizes with the host.
        if not (padding | (observed & torch.isfinite(context))).all():
            raise ValueError('Moirai execution requires finite, fully observed histories after left padding')

        horizon = key.prediction_length
        graph = getattr(self, 'fixed_forecast', None)
        if graph is not None and graph.mode == 'mixed' and horizon == MIXED_GRAPH_HORIZON and len(batch.requests) > 1:
            # A larger GEMM can change rounding across 16 recursive rounds.
            # Keep each client's native row count even when slots share a batch.
            parts = []
            for part in batch.plan.request_slices:
                rows = slice(part.start, part.stop)
                parts.append(self._forecast_by_length(
                    context[rows], observed[rows], padding[rows], horizon, lengths[rows]))
            quantiles = torch.cat(parts)
        elif self.request_split is not None and len(batch.requests) > 1 and len(set(lengths)) == 1:
            # Experimental: each request's linear layers see its own row count,
            # so a shared call rounds like the same request alone (#151).
            with self.request_split.rows(len(request.context_lengths) for request in batch.requests):
                quantiles = self._forecast_by_length(context, observed, padding, horizon, lengths)
        else:
            quantiles = self._forecast_by_length(context, observed, padding, horizon, lengths)
        channels = [FORECAST_SETTINGS.quantiles.index(level) for level in key.quantile_levels]
        return ExecutionResult(batch, quantiles[:, channels])

    def _forecast_by_length(self, context, observed, padding, horizon, lengths):
        """Use CPU lengths to group device tensors into native batch shapes."""
        graph = getattr(self, 'fixed_forecast', None)
        if graph is not None:
            result = graph.try_forecast(context, lengths, horizon)
            if result is not None:
                return result
        result = self._eager_by_length(context, observed, padding, horizon, lengths)
        finished = getattr(graph, 'finished', None)
        if finished is not None:
            finished()
        return result

    def _eager_by_length(self, context, observed, padding, horizon, lengths):
        # The caller checked the entire request once. A subgroup of a padded
        # request must never count as a replay, even if it happens to fit the graph.
        unique_lengths = sorted(set(lengths))
        if len(unique_lengths) == 1:
            length = unique_lengths[0]
            return self._forecast(context[:, -length:], observed[:, -length:], padding[:, -length:], horizon)
        result = context.new_empty((context.shape[0], len(FORECAST_SETTINGS.quantiles), horizon))
        # A cycle of three or more lengths evicts each runner before its next use.
        for length in unique_lengths:
            rows = [index for index, value in enumerate(lengths) if value == length]
            result[rows] = self._forecast(context[rows, -length:], observed[rows, -length:],
                                          padding[rows, -length:], horizon)
        return result

    def _forecast(self, context, observed, padding, horizon):
        """Run the native decoder on [rows, width] values and masks on the model device.

        Use separate observation and padding masks. Native NumPy preprocessing
        repeats the first observation for left padding in ragged batches.
        Keep patching, sample and time IDs, normalization, recursion and cropping
        in ``Moirai2Forecast.forward``. Return [rows, 9, horizon] in checkpoint
        quantile order.
        """
        # Match native zero padding in partial patches. Multiplication by
        # a false mask would leave NaNs in the scaler input.
        target = context.masked_fill(~observed, 0)
        key = (context.shape[-1], horizon, context.device)
        cached = self._cached_runner
        if cached is not None and cached[0] == key and cached[1].module is self.model:
            runner = cached[1]
        else:
            runner = self._forecast_runner(key, cached)
        if self.model.training:
            runner.eval()
        quantiles = runner(past_target=target.unsqueeze(-1), past_observed_target=observed.unsqueeze(-1),
                           past_is_pad=padding)
        # Even a contiguous view can retain the full quantile grid or extra
        # forecast patches. Copy the result to fit the output memory budget.
        return quantiles.clone(memory_format=torch.contiguous_format)

    def _forecast_runner(self, key, cached):
        """Reuse the previous runner if its shape matches, or build a new one."""
        width, horizon, device = key
        previous = None
        if cached is not None and cached[0][2] == device and cached[1].module is self.model:
            previous = (cached[0], cached[1])
            secondary = cached[2]
            if secondary is not None and secondary[0] == key:
                runner = secondary[1]
                self._cached_runner = (key, runner, previous)
                return runner

        runner = _InferenceMoiraiForecast(
            module=self.model, prediction_length=horizon, context_length=width,
            target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
        ).to(device).eval()
        self._cached_runner = (key, runner, previous)
        return runner


def compile_model(model):
    """Compile the encoder and keep native scaling and quantile recursion in eager mode."""
    from uni2ts.module.attention import GroupedQueryAttention
    from uni2ts.module.ffn import FeedForward
    from uni2ts.module.norm import RMSNorm
    from uni2ts.module.position.attn_projection import QueryKeyProjection

    native_calls = []
    for module in model.encoder.modules():
        if isinstance(module, QueryKeyProjection):
            # Read these cached properties before tracing to avoid locks in the trace.
            _ = module.proj_width, module.split_sizes
        if isinstance(module, (RMSNorm, GroupedQueryAttention)):
            native_calls.append((module, 'forward'))
        if isinstance(module, FeedForward):
            native_calls.append((module, 'activation'))
    compile_core(model.encoder, native_calls)
