"""Run tensor forecasts with the pinned TimesFM 2.5 decoder."""

import os
from contextlib import contextmanager
from dataclasses import replace

import torch
import timesfm
from timesfm.torch.util import revin
from torch.nn import functional as F

from vtsfm.execution import ExecutionResult, PreparedBatch
from vtsfm.precision import PRECISION_ENV, configure_precision
from vtsfm.compilation import compile_core, compile_method, execution_mode
from vtsfm.stepping import CONTINUOUS_ENV

from .graph_config import FORECAST_MODE_ENV, validate_fixed_forecast_execution
from .patch_statistics_config import EAGER_PATCH_GEOMETRIES, EAGER_PATCH_STATS_ENV, validate_eager_patch_stats
from .sign_batch import WIDER_INDUCTOR_OPTIONS, install_split_linear, native_arithmetic, request_statistics
from .spec import FORECAST_SETTINGS, MODEL_ID, MODEL_REVISION, TIMESFM25, compile_scope, flip_layout


class TimesFMRuntime:
    eager_patch_statistics = False
    flip_layout = 'split-linear'
    _split_linear_rows = None
    # Set by the worker when VTSFM_FUSE_CONTEXTS=1: fused requests of any shape use
    # the split-linear layout, not only the geometries in _SPLIT_LINEAR_SHAPES.
    split_linear_any_shape = False

    def __init__(self, config):
        execution = execution_mode()
        scope = compile_scope(os.environ, execution, os.environ.get(PRECISION_ENV),
                              continuous=os.environ.get(CONTINUOUS_ENV) == '1')
        if FORECAST_MODE_ENV in os.environ:
            validate_fixed_forecast_execution(os.environ.get(PRECISION_ENV), execution)
            if scope != 'core':
                raise ValueError('TimesFM positioned forecasts require the standard whole-forecast serving path')
        self.compile_scope = 'eager' if scope == 'core' and execution == 'eager' else scope
        self.flip_layout = flip_layout(os.environ, os.environ.get(PRECISION_ENV), execution=execution)
        self.eager_patch_statistics = os.environ.get(EAGER_PATCH_STATS_ENV) == '1'
        if self.eager_patch_statistics:
            validate_eager_patch_stats(os.environ.get(PRECISION_ENV), execution,
                                       continuous=os.environ.get(CONTINUOUS_ENV) == '1',
                                       graph=FORECAST_MODE_ENV in os.environ,
                                       scope=scope, layout=self.flip_layout)
        self.precision = configure_precision('timesfm25', os.environ.get(PRECISION_ENV) or 'fp32')
        self.model = timesfm.TimesFM_2p5_200M_torch(torch_compile=False).model
        if self.precision == 'bf16':
            from .precision import prepare_native_bf16

            self._precision_handles = prepare_native_bf16(self.model)
        if self.flip_layout == 'split-linear':
            self._split_linear_rows = install_split_linear(self.model)
        self.fixed_forecast = None
        self.positioned_forecast = None
        if self.compile_scope == 'core':
            compile_model(self.model)
        elif self.compile_scope in ('wide', 'whole'):
            compile_method(self.model, 'forward', native_arithmetic(self.model),
                           inductor_options=WIDER_INDUCTOR_OPTIONS)
            if self.compile_scope == 'whole':
                # Keep upstream running statistics eager. decode() calls the
                # compiled model.forward for prefill and every continuation.
                compile_method(self, '_forecast_body', [(self, '_normalize'), (self.model, 'decode')],
                               inductor_options=WIDER_INDUCTOR_OPTIONS)
        elif self.compile_scope in ('positioned-eager', 'positioned'):
            from .positioned_compile import PositionedForecast

            self.positioned_forecast = PositionedForecast(self, compiled=self.compile_scope == 'positioned')

    @torch.inference_mode()
    def forecast(self, context, horizon):
        """Return forecasts of shape ``[rows, 9, horizon]`` on the model device.

        Supply finite histories of shape ``[rows, context]``. Use NaN only for
        left padding.
        """
        context = context.to(device=next(self.model.parameters()).device, dtype=torch.float32)
        policy = getattr(self, 'fixed_forecast', None)
        if policy is not None:
            output = policy.try_forecast(context, horizon)
            if output is not None:
                return output
        output = self._forecast(context, torch.isfinite(context), horizon)
        finished = getattr(policy, 'finished', None)
        if finished is not None:
            finished()
        return output

    @torch.inference_mode()
    def execute(self, batch: PreparedBatch) -> ExecutionResult:
        """Forecast independent rows with equal history lengths on the model device.

        Return the requested quantiles in batch order as ``[rows, quantiles, horizon]``.
        """
        if self.precision == 'bf16' and len(batch.requests) > 1:
            raise ValueError('TimesFM BF16 requires one independent forecast request per model call')
        if self.flip_layout == 'split' and len(batch.requests) > 1:
            raise ValueError('TimesFM split flips require one independent forecast request per model call')
        key = batch.plan.key
        if (key.adapter, key.model_id, key.model_revision) != ('timesfm25', MODEL_ID, MODEL_REVISION):
            raise ValueError('Batch key does not match the TimesFM checkpoint')
        capabilities = TIMESFM25.execution_capabilities
        capabilities.validate_key(key)
        if batch.requests[0].capabilities not in (capabilities, replace(capabilities, supports_ragged_batching=True)):
            raise ValueError('Prepared batch must use the TimesFM execution capabilities')
        device = next(self.model.parameters()).device
        if batch.requests[0].context.device != device:
            raise ValueError('Prepared TimesFM inputs must be on the model device')

        # Extra padding changes normalization even when masked. Keep the
        # history width that each row would have in a separate forecast.
        lengths = [n for request in batch.requests for n in request.context_lengths]
        length = lengths[0] if len(set(lengths)) == 1 else None
        if length is not None:
            context = torch.cat([request.context[:, -length:] for request in batch.requests])
            observed = torch.cat([request.observed_mask[:, -length:] for request in batch.requests])
            if not (observed & torch.isfinite(context)).all():
                raise ValueError('Prepared TimesFM histories must be finite and fully observed after left padding')
        else:
            # Dynamic graphs leave ragged calls to the eager path below.
            fixed = getattr(self, 'fixed_forecast', None)
            if (fixed is not None and not getattr(fixed, 'dynamic', False)
                    ) or getattr(self, 'positioned_forecast', None) is not None:
                raise ValueError('TimesFM fixed or positioned forecasts require equal history lengths')
            context, observed = self._patch_padded(batch, lengths)
        request_rows = tuple(request.context.shape[0] for request in batch.requests)
        policy = getattr(self, 'fixed_forecast', None)
        quantiles = None
        if policy is not None and length is not None:
            quantiles = policy.try_forecast(context, key.prediction_length, prevalidated=True, request_rows=request_rows)
        elif policy is not None:
            # Only the dynamic policy reaches here: _patch_padded checked the left padding.
            quantiles = policy.try_forecast(context, key.prediction_length, prevalidated=True,
                                            request_rows=request_rows, observed=observed)
        if quantiles is None:
            quantiles = self._forecast(context, observed, key.prediction_length, request_rows=request_rows)
            finished = getattr(policy, 'finished', None)
            if finished is not None:
                finished()
        return ExecutionResult(batch, torch.stack([
            quantiles[:, FORECAST_SETTINGS.quantiles.index(level)] for level in key.quantile_levels
        ], dim=1))

    def _patch_padded(self, batch, lengths):
        # Unequal histories share a call only when each pads to the same number of
        # patches alone. _normalize() then builds the same zero-padded values, mask
        # and statistics for every row as a separate forecast would.
        width = batch.requests[0].context.shape[1]
        patch = self.model.p
        if any(request.context.shape[1] != width for request in batch.requests) or any(
                -(-n // patch) != -(-width // patch) for n in lengths):
            raise ValueError('Prepared TimesFM histories of unequal length must pad to the same patch count')
        context = torch.cat([request.context for request in batch.requests])
        observed = torch.cat([request.observed_mask for request in batch.requests])
        expected = (torch.arange(width, device=context.device)
                    >= width - torch.tensor(lengths, device=context.device).unsqueeze(-1))
        if not torch.equal(observed, expected) or not torch.isfinite(context[observed]).all():
            raise ValueError('Prepared TimesFM histories must be finite and observed only after left padding')
        return context, observed

    def _decode_quantiles(self, context, padding, horizon):
        if (self.eager_patch_statistics and self._split_linear_rows.get()
                and horizon == 96 and self.model.p == 32 and self.model.o >= horizon
                and tuple(context.shape) in EAGER_PATCH_GEOMETRIES and context.is_cuda
                and torch.cuda.get_device_capability(context.device) == (8, 0)):
            from .patch_statistics import eager_prefill_quantiles

            return eager_prefill_quantiles(self.model, context, padding, horizon)
        prefill, spread, autoregressive = self.model.decode(horizon, context, padding)
        blocks = [prefill[:, -1]]
        if autoregressive is not None:
            blocks.append(autoregressive.flatten(1, 2))
        # Channel zero is the point head. The public API returns quantiles 1–9.
        return torch.cat(blocks, dim=1)[:, :horizon, 1:], spread[:, :horizon, 1:]

    @contextmanager
    def split_linear(self, rows):
        """Preserve each request's projection sizes for both signs of one decode."""
        if self._split_linear_rows is None:
            self._split_linear_rows = install_split_linear(self.model)
        token = self._split_linear_rows.set(rows)
        try:
            yield
        finally:
            self._split_linear_rows.reset(token)

    def _forecast(self, context, observed, horizon, *, request_rows=None):
        if getattr(self.model, '_vtsfm_paged_stepper_mode', None) == 'patched':
            raise ValueError('TimesFM model is owned by a paged stepper. Close it before running a whole forecast.')
        if not 1 <= horizon <= self.model.os:
            raise ValueError(f'TimesFM forecast horizon must be in [1,{self.model.os}]')
        positioned = getattr(self, 'positioned_forecast', None)
        if positioned is not None:
            return positioned.run(context, observed, horizon, request_rows=request_rows)
        rows = request_rows or (context.shape[0],)
        if self.flip_layout == 'split-linear' and (
                (self.split_linear_any_shape and _supports_fused_any_shape(context, request_rows))
                or _supports_split_linear(context, observed, horizon, request_rows)):
            with self.split_linear(rows):
                return self._forecast_body(context, observed, horizon)
        # Unqualified inputs use the native two calls per independent request.
        if len(rows) == 1:
            return self._forecast_body(context, observed, horizon)
        inputs = zip(context.split(rows), observed.split(rows), strict=True)
        return torch.cat([self._forecast_body(x, mask, horizon) for x, mask in inputs])

    def _normalize(self, context, observed):
        # Follow the pinned Google TimesFM 2.5 forecast closure (Apache-2.0).
        # Its outer normalization includes zero left padding to the next patch.
        left = -context.shape[-1] % self.model.p
        values = F.pad(context.masked_fill(~observed, 0), (left, 0))
        padding = F.pad(~observed, (left, 0), value=True)
        positive = (values >= 0).all(dim=-1, keepdim=True).unsqueeze(-1)
        rows = self._split_linear_rows.get() if self._split_linear_rows is not None else ()
        mean, std = request_statistics(values, rows)
        return revin(values, mean, std, reverse=False), padding, positive, mean, std

    def _forecast_body(self, context, observed, horizon):
        normalized, padding, positive, mean, std = self._normalize(context, observed)
        forecast, flipped_forecast, spread, flipped_spread = self._decode_flips(normalized, padding, horizon)
        forecast = (forecast - flipped_forecast.flip(-1)) / 2
        spread = (spread - flipped_spread.flip(-1)) / 2

        median = forecast[..., 4:5]
        continuous = spread - spread[..., 4:5] + median
        # Enforce monotonic quantiles by clipping outward from the fixed median.
        lower = torch.cat((median, continuous[..., :4].flip(-1)), dim=-1)
        upper = torch.cat((median, continuous[..., 5:]), dim=-1)
        lower = lower.cummin(dim=-1).values[..., 1:].flip(-1)
        upper = upper.cummax(dim=-1).values[..., 1:]
        quantiles = revin(torch.cat((lower, median, upper), dim=-1), mean, std, reverse=True)
        return torch.where(positive, quantiles.clamp_min(0), quantiles).transpose(1, 2)

    def _decode_flips(self, normalized, padding, horizon):
        if self._split_linear_rows is None or not self._split_linear_rows.get():
            forecast, spread = self._decode_quantiles(normalized, padding, horizon)
            flipped_forecast, flipped_spread = self._decode_quantiles(-normalized, padding, horizon)
            return forecast, flipped_forecast, spread, flipped_spread

        rows = normalized.shape[0]
        both, both_spread = self._decode_quantiles(
            torch.cat((normalized, -normalized)), padding.repeat(2, 1), horizon)
        return both[:rows], both[rows:], both_spread[:rows], both_spread[rows:]


# (series, history, horizon) checked against native FP32 on SM80.
# Autoregressive steps reuse earlier predictions, so qualify each horizon.
_SPLIT_LINEAR_SHAPES = frozenset({
    *((rows, width, 96) for rows in range(1, 17) for width in (128, 512, 1024, 2048, 7168, 8192)),
    *((rows, width, horizon) for rows in (1, 2) for width in (128, 512)
      for horizon in (128, 129, 256, 384, 513, 1024)),
    (1, 128, 17), (2, 128, 32), (7, 128, 32),
    (1, 2048, 1024), (16, 2048, 800), (16, 8192, 1024),
})


# GPUs allowed to run fused split-linear forecasts at any geometry. 8.0 (A100) is the
# reference GPU this path was written for; its native trace-shape probe
# (benchmarks/timesfm_trace_probe.py) is still pending in #155. 8.6 (RTX A6000) and
# 8.9 (L40S) matched official TimesFM run one series at a time within 1e-4 on that
# probe (Insomnia, max difference 3.8e-6 and 3.1e-6). Add a capability only after
# the probe passes on it.
FUSED_ANY_SHAPE_CAPABILITIES = ((8, 0), (8, 6), (8, 9))


def _supports_fused_any_shape(context, request_rows):
    # Opt-in (VTSFM_FUSE_CONTEXTS=1): several fused requests at any geometry in FP32
    # on a probed GPU. A lone request keeps the listed geometries below.
    return (request_rows is not None and len(request_rows) > 1
            and context.is_cuda and context.dtype == torch.float32
            and torch.cuda.get_device_capability(context.device) in FUSED_ANY_SHAPE_CAPABILITIES)


def _supports_split_linear(context, observed, horizon, request_rows=None):
    # execute() already validated every mask. Avoid synchronizing the GPU again
    # for each request in a fused batch.
    rows = request_rows or (context.shape[0],)
    return (all((n, context.shape[1], horizon) in _SPLIT_LINEAR_SHAPES for n in rows)
            and context.is_cuda and context.dtype == torch.float32
            and torch.cuda.get_device_capability(context.device) == (8, 0)
            and (request_rows is not None or bool(observed.all())))


def compile_model(model):
    """Compile the model forward pass with native arithmetic at sensitive operations."""
    compile_core(model, native_arithmetic(model))
