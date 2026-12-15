"""Run tensor forecasts with the pinned TimesFM 2.5 decoder."""

import os
from contextvars import ContextVar

import torch
import timesfm
from timesfm.torch.util import revin
from torch.nn import functional as F

from vtsfm.execution import ExecutionResult, PreparedBatch
from vtsfm.precision import PRECISION_ENV, configure_precision
from vtsfm.compilation import compile_core, compile_method, execution_mode
from vtsfm.config import FORECAST_BATCH_ROWS_ENV
from vtsfm.stepping import CONTINUOUS_ENV

from .graph_config import FORECAST_MODE_ENV, validate_fixed_forecast_execution
from .patch_statistics_config import EAGER_PATCH_GEOMETRIES, EAGER_PATCH_STATS_ENV, validate_eager_patch_stats
from .spec import FORECAST_SETTINGS, MODEL_ID, MODEL_REVISION, TIMESFM25, compile_scope, flip_layout


# The adapter manages CUDA graph replay and the fixed buffers.
_WIDER_INDUCTOR_OPTIONS = {'triton.cudagraphs': False}


class TimesFMRuntime:
    eager_patch_statistics = False

    def __init__(self, config):
        execution = execution_mode()
        scope = compile_scope(os.environ, execution, os.environ.get(PRECISION_ENV),
                              continuous=os.environ.get(CONTINUOUS_ENV) == '1')
        if FORECAST_MODE_ENV in os.environ:
            validate_fixed_forecast_execution(os.environ.get(PRECISION_ENV), execution)
            if scope != 'core':
                raise ValueError('TimesFM positioned forecasts require the standard whole-forecast serving path')
        self.compile_scope = 'eager' if scope == 'core' and execution == 'eager' else scope
        self.flip_layout = flip_layout(os.environ, os.environ.get(PRECISION_ENV), execution=execution,
            independent_whole_forecast=(
                FORECAST_MODE_ENV not in os.environ and os.environ.get(CONTINUOUS_ENV) != '1'
                and os.environ.get(FORECAST_BATCH_ROWS_ENV, '0') == '0'
                and scope not in ('positioned', 'positioned-eager')
            ))
        self.eager_patch_statistics = os.environ.get(EAGER_PATCH_STATS_ENV) == '1'
        if self.eager_patch_statistics:
            validate_eager_patch_stats(os.environ.get(PRECISION_ENV), execution,
                                       continuous=os.environ.get(CONTINUOUS_ENV) == '1',
                                       graph=FORECAST_MODE_ENV in os.environ,
                                       scope=scope, layout=self.flip_layout)
        self.precision = configure_precision(
            'timesfm25',
            'fp32' if self.eager_patch_statistics or scope != 'core' or self.flip_layout != 'packed' else None,
        )
        self.model = timesfm.TimesFM_2p5_200M_torch(torch_compile=False).model
        if self.flip_layout == 'split-linear':
            self._split_linear_rows = _install_split_linear(self.model)
        self.fixed_forecast = None
        self.positioned_forecast = None
        if self.compile_scope == 'core':
            compile_model(self.model)
        elif self.compile_scope == 'wide':
            compile_method(self.model, 'forward', inductor_options=_WIDER_INDUCTOR_OPTIONS)
        elif self.compile_scope == 'whole':
            compile_method(self, '_forecast', inductor_options=_WIDER_INDUCTOR_OPTIONS)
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
            if policy.split_flips:
                return self._forecast(context, torch.isfinite(context), horizon, split_flips=True)
        return self._forecast(context, torch.isfinite(context), horizon)

    @torch.inference_mode()
    def execute(self, batch: PreparedBatch) -> ExecutionResult:
        """Forecast independent rows with equal history lengths on the model device.

        Return the requested quantiles in batch order as ``[rows, quantiles, horizon]``.
        """
        if getattr(self, 'flip_layout', 'packed') != 'packed' and len(batch.requests) > 1:
            raise ValueError('TimesFM split flips require one independent forecast request per model call')
        key = batch.plan.key
        if (key.adapter, key.model_id, key.model_revision) != ('timesfm25', MODEL_ID, MODEL_REVISION):
            raise ValueError('Batch key does not match the TimesFM checkpoint')
        capabilities = TIMESFM25.execution_capabilities
        capabilities.validate_key(key)
        if batch.requests[0].capabilities != capabilities:
            raise ValueError('Prepared batch must use the TimesFM execution capabilities')
        device = next(self.model.parameters()).device
        if batch.requests[0].context.device != device:
            raise ValueError('Prepared TimesFM inputs must be on the model device')

        # Extra padding changes normalization even when masked. Keep the
        # history width that each row would have in a separate forecast.
        length = batch.requests[0].context_lengths[0]
        if any(n != length for request in batch.requests for n in request.context_lengths):
            raise ValueError('Prepared TimesFM batches require equal history lengths')
        context = torch.cat([request.context[:, -length:] for request in batch.requests])
        observed = torch.cat([request.observed_mask[:, -length:] for request in batch.requests])
        if not (observed & torch.isfinite(context)).all():
            raise ValueError('Prepared TimesFM histories must be finite and fully observed after left padding')
        policy = getattr(self, 'fixed_forecast', None)
        quantiles = None
        if policy is not None:
            quantiles = policy.try_forecast(context, key.prediction_length, prevalidated=True)
        if quantiles is None:
            split_flips = True if policy is not None and policy.split_flips else None
            quantiles = self._forecast(context, observed, key.prediction_length, split_flips=split_flips)
        return ExecutionResult(batch, torch.stack([
            quantiles[:, FORECAST_SETTINGS.quantiles.index(level)] for level in key.quantile_levels
        ], dim=1))

    def _decode_quantiles(self, context, padding, horizon):
        if (self.eager_patch_statistics and horizon == 96 and self.model.p == 32 and self.model.o >= horizon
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

    def _forecast(self, context, observed, horizon, *, split_flips=None, decode_quantiles=None):
        if getattr(self.model, '_vtsfm_paged_stepper_mode', None) == 'patched':
            raise ValueError('TimesFM model is owned by a paged stepper. Close it before running a whole forecast.')
        if not 1 <= horizon <= self.model.os:
            raise ValueError(f'TimesFM forecast horizon must be in [1,{self.model.os}]')
        positioned = getattr(self, 'positioned_forecast', None)
        if positioned is not None:
            return positioned.run(context, observed, horizon)
        # Follow the pinned Google TimesFM 2.5 forecast closure (Apache-2.0).
        # Its outer normalization includes zero left padding to the next patch.
        left = -context.shape[-1] % self.model.p
        values = F.pad(context.masked_fill(~observed, 0), (left, 0))
        padding = F.pad(~observed, (left, 0), value=True)
        positive = (values >= 0).all(dim=-1, keepdim=True).unsqueeze(-1)
        mean = values.mean(dim=-1, keepdim=True)
        std = values.std(dim=-1, keepdim=True)
        normalized = revin(values, mean, std, reverse=False)

        layout = getattr(self, 'flip_layout', 'packed')
        if split_flips is None and layout == 'split-linear':
            use_split_linear = _supports_split_linear(context, observed, horizon)
            token = self._split_linear_rows.set(context.shape[0] if use_split_linear else 0)
            try:
                forecast, flipped_forecast, spread, flipped_spread = self._decode_flips(
                    normalized, padding, horizon, packed=use_split_linear)
            finally:
                self._split_linear_rows.reset(token)
        else:
            # A fixed graph can override the default layout to run each sign separately.
            if split_flips is None:
                split_flips = layout == 'split'
            forecast, flipped_forecast, spread, flipped_spread = self._decode_flips(
                normalized, padding, horizon, packed=not split_flips, decode_quantiles=decode_quantiles)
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

    def _decode_flips(self, normalized, padding, horizon, *, packed, decode_quantiles=None):
        if not packed:
            # Use the native batch size for each sign. Packing both signs can
            # change how matrix multiplication rounds FP32 results.
            decode = self._decode_quantiles if decode_quantiles is None else decode_quantiles
            forecast, spread = decode(normalized, padding, horizon)
            flipped_forecast, flipped_spread = decode(-normalized, padding, horizon)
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


def _supports_split_linear(context, observed, horizon):
    return ((*context.shape, horizon) in _SPLIT_LINEAR_SHAPES and context.is_cuda
            and context.dtype == torch.float32 and torch.cuda.get_device_capability(context.device) == (8, 0)
            and bool(observed.all()))


def _install_split_linear(model):
    """Keep native batch sizes for projections and small hidden-state reductions."""
    from timesfm.torch.normalization import RMSNorm

    # Use these overrides only in eager mode. The branch depends on a ContextVar
    # set for each decode. Compilation can specialize the branch, and CUDA
    # graphs replay the kernels selected during capture.
    active_rows = ContextVar('timesfm_split_linear_rows', default=0)

    def wrap(forward, *, small_blocks_only=False):
        def split_forward(inputs):
            rows = active_rows.get()
            if not rows or (small_blocks_only and (rows >= 4 or inputs.shape[1] != model.m)):
                return forward(inputs)
            return torch.cat((forward(inputs[:rows]), forward(inputs[rows:])))

        return split_forward

    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = wrap(module.forward)
        elif isinstance(module, RMSNorm) and module.num_features == model.md:
            # Packing can change FP32 reduction order for 1–3 series with four
            # patches, both at 128-point prefill and at each continuation.
            module.forward = wrap(module.forward, small_blocks_only=True)
    return active_rows


def compile_model(model):
    """Compile the neural core and keep normalization, activations and SDPA eager."""
    from timesfm.torch.normalization import RMSNorm
    from timesfm.torch.transformer import MultiHeadAttention

    native_calls = []
    for module in model.modules():
        if isinstance(module, (RMSNorm, torch.nn.ReLU, torch.nn.SiLU, torch.nn.GELU)):
            native_calls.append((module, 'forward'))
        if isinstance(module, MultiHeadAttention):
            native_calls.append((module, 'attention_fn'))
    compile_core(model, native_calls)
