"""Pinned TimesFM checkpoint and pooling settings."""

from dataclasses import replace
import json
from vtsfm.adapters.base import AdapterSpec, FORECAST_VLLM_ARGS
from vtsfm.adapters.forecast import ForecastSettings
from vtsfm.execution import ExecutionCapabilities
from vtsfm.stepping import CONTINUOUS_ENV
from .admission import DEFAULT_LIMITS
from .graph_config import FORECAST_MODE_ENV
from .patch_statistics_config import EAGER_PATCH_STATS_ENV

MODEL_ID = 'google/timesfm-2.5-200m-pytorch'
MODEL_REVISION = '1d952420fba87f3c6dee4f240de0f1a0fbc790e3'
FORECAST_SETTINGS = ForecastSettings(
    max_context=8192, max_horizon=1024,
    quantiles=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    default_horizon=96, default_quantiles=(0.1, 0.5, 0.9),
)
COMPILE_SCOPE_ENV = 'VTSFM_TIMESFM_COMPILE_SCOPE'
COMPILE_SCOPES = ('core', 'wide', 'whole', 'positioned-eager', 'positioned')
FLIP_LAYOUT_ENV = 'VTSFM_TIMESFM_FLIP_LAYOUT'


def compile_scope(environment, execution, precision, *, continuous=False):
    """Select the default neural core or an experimental FP32 execution scope."""
    scope = environment.get(COMPILE_SCOPE_ENV, 'core')
    if scope not in COMPILE_SCOPES:
        raise ValueError(f'{COMPILE_SCOPE_ENV} must be one of {COMPILE_SCOPES}, got {scope!r}')
    required_mode = 'eager' if scope == 'positioned-eager' else 'compile'
    if scope != 'core' and (execution != required_mode or precision not in (None, 'fp32') or continuous):
        raise ValueError(f'TimesFM {scope} requires whole-forecast serving with '
                         f'--forecast-execution {required_mode} and FP32')
    return scope


def flip_layout(environment, precision, *, execution):
    """Select how to batch the two signs without loading the model."""
    from vtsfm.config import FORECAST_BATCH_ROWS_ENV

    independent = (
        precision in (None, 'fp32', 'tf32', 'bf16')
        and FORECAST_MODE_ENV not in environment
        and environment.get(CONTINUOUS_ENV) != '1'
        and environment.get(FORECAST_BATCH_ROWS_ENV, '0') == '0'
        and environment.get(COMPILE_SCOPE_ENV) not in ('positioned', 'positioned-eager')
    )
    if precision == 'bf16' and (
        not independent or execution != 'eager' or environment.get(EAGER_PATCH_STATS_ENV) == '1'
        or environment.get(FLIP_LAYOUT_ENV, 'split-linear') != 'split-linear'
    ):
        raise ValueError('TimesFM BF16 requires independent eager whole forecasts with split-linear projections')
    # Keep each sign's native GEMM shape. Packing can change rounding.
    if FLIP_LAYOUT_ENV not in environment:
        if independent and execution == 'eager' and environment.get(EAGER_PATCH_STATS_ENV) != '1':
            return 'split-linear'
        return 'packed'
    layout = environment[FLIP_LAYOUT_ENV]
    layouts = ('packed', 'split', 'split-linear')
    if layout not in layouts:
        raise ValueError(f'{FLIP_LAYOUT_ENV} must be one of {layouts}, got {layout!r}')
    if layout == 'split' and (not independent or precision == 'tf32'):
        raise ValueError('TimesFM split flips require independent whole-forecast serving in FP32')
    if layout == 'split-linear' and (not independent or execution != 'eager'):
        raise ValueError('TimesFM split-linear flips require independent eager whole-forecast serving in FP32 or TF32')
    return layout


TIMESFM25 = AdapterSpec(
    name='timesfm25', model_id=MODEL_ID, model_revision=MODEL_REVISION,
    architectures=('VTSFMTimesFMForForecasting',),
    model_class='vtsfm.adapters.timesfm25.model:VTSFMTimesFMForForecasting',
    io_processor_class='vtsfm.adapters.timesfm25.io_processor.TimesFMIOProcessor',
    upstream_io_plugin=None,
    native_server_module=None,
    vllm_args=FORECAST_VLLM_ARGS + (
        '--hf-overrides', json.dumps({'architectures': ['VTSFMTimesFMForForecasting']}),
    ),
    supports_group_attention=False,
    admission_limits=DEFAULT_LIMITS,
    # One A100 worker step ran 16 maximum-size requests, one model call per request.
    eager_fp32_admission_ceiling=replace(
        DEFAULT_LIMITS, max_scheduled_requests=16, max_forward_bytes=88_081_408),
    admission_cost='vtsfm.adapters.timesfm25.admission:forecast_cost',
    execution_capabilities=ExecutionCapabilities(
        max_context=FORECAST_SETTINGS.max_context, max_horizon=FORECAST_SETTINGS.max_horizon,
        quantiles=FORECAST_SETTINGS.quantiles, input_patch_size=32, output_block_size=128,
        supports_point_forecast=False,
        supports_block_stepping=True,
        execution_options=(('normalize_inputs', 'true'), ('use_continuous_quantile_head', 'true'),
            ('force_flip_invariance', 'true'), ('infer_is_positive', 'true'),
            ('fix_quantile_crossing', 'true')),
    ),
)
