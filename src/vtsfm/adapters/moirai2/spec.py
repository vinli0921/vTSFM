"""Pinned Moirai checkpoint and pooling settings."""

from dataclasses import fields, replace
import json
import os

from vtsfm.adapters.base import AdapterSpec, FORECAST_VLLM_ARGS
from vtsfm.adapters.forecast import ForecastSettings
from vtsfm.execution import ExecutionCapabilities
from .admission import DEFAULT_LIMITS, OUTPUT_BLOCK_SIZE, PATCH_SIZE, forecast_cost

MODEL_ID = 'Salesforce/moirai-2.0-R-small'
MODEL_REVISION = '30f43ff08c8494f4943ae1521e9d4e94a0fbb389'
BLOCK_GRAPH_ENV = 'VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH'
FORECAST_GRAPH_ENV = 'VTSFM_MOIRAI_FORECAST_GRAPH'
FORECAST_GRAPH_SHAPE = (5, 512, 96)
MIXED_GRAPH_SHAPES = tuple((rows, 512, 1024) for rows in (2, 4, 6, 8))
MIXED_GRAPH_SLOTS = 4
MIXED_GRAPH_ROWS = MIXED_GRAPH_SHAPES[-1][0]
FORECAST_SETTINGS = ForecastSettings(
    max_context=7168, max_horizon=1024,
    quantiles=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    default_horizon=96, default_quantiles=(0.1, 0.5, 0.9),
)
# GPU tests check the patch and block sizes against the pinned checkpoint.
MOIRAI2 = AdapterSpec(
    name='moirai2', model_id=MODEL_ID, model_revision=MODEL_REVISION,
    architectures=('VTSFMMoiraiForForecasting',),
    model_class='vtsfm.adapters.moirai2.model:VTSFMMoiraiForForecasting',
    io_processor_class='vtsfm.adapters.moirai2.io_processor.MoiraiIOProcessor',
    upstream_io_plugin=None,
    native_server_module=None,
    vllm_args=FORECAST_VLLM_ARGS + (
        '--hf-overrides', json.dumps({'architectures': ['VTSFMMoiraiForForecasting'],
                                     'num_attention_heads': 6}),
    ),
    supports_group_attention=False,
    admission_limits=DEFAULT_LIMITS,
    # The wider A100 profile covers 16 maximum-size requests in one worker step.
    eager_fp32_admission_ceiling=replace(
        DEFAULT_LIMITS,
        max_execution_rows=16,
        max_execution_work=571_669_504,
        max_scheduled_requests=16,
        max_forward_bytes=59_769_856,
    ),
    admission_cost='vtsfm.adapters.moirai2.admission:forecast_cost',
    execution_capabilities=ExecutionCapabilities(
        max_context=FORECAST_SETTINGS.max_context, max_horizon=FORECAST_SETTINGS.max_horizon,
        quantiles=FORECAST_SETTINGS.quantiles, supports_point_forecast=False,
        input_patch_size=PATCH_SIZE, output_block_size=OUTPUT_BLOCK_SIZE,
        supports_ragged_batching=True, supports_block_stepping=True,
        # tests/test_moirai_runtime.py compares masked rows with separate native GPU forecasts.
    ),
)

MOIRAI_ATTENTION_ENV = 'VTSFM_MOIRAI_ATTENTION'
MOIRAI_ATTENTION_MODES = ('upstream', 'univariate')


def forecast_graph_mode(environ=None):
    value = (os.environ if environ is None else environ).get(FORECAST_GRAPH_ENV, '0')
    if value not in ('0', '1', 'mixed'):
        raise ValueError(f'{FORECAST_GRAPH_ENV} must be 0 or 1 or mixed')
    return {'0': None, '1': 'fixed', 'mixed': 'mixed'}[value]


def validate_forecast_graph_admission(limits, *, mixed=False):
    # The wider eager profile excludes the resident graph pool.
    for field in fields(DEFAULT_LIMITS):
        if getattr(limits, field.name) > getattr(DEFAULT_LIMITS, field.name):
            raise ValueError(f'Moirai CUDA graphs require the default numerical admission ceiling ({field.name})')
    if mixed:
        # One request has two rows. The largest fused call has eight.
        limits.validate_request(forecast_cost(*MIXED_GRAPH_SHAPES[0]))
        cost = forecast_cost(*MIXED_GRAPH_SHAPES[-1])
        if limits.execution_row_cap(cost.work_units // cost.rows) < cost.rows:
            raise ValueError('Moirai mixed CUDA graphs require capacity for eight execution rows at C512/H1024')
    else:
        limits.validate_request(forecast_cost(*FORECAST_GRAPH_SHAPE))


def resolve_attention_mode(environ=None, *, default='univariate'):
    """Validate an explicit setting or use the default for this execution mode."""
    value = (os.environ if environ is None else environ).get(MOIRAI_ATTENTION_ENV, default)
    if value not in MOIRAI_ATTENTION_MODES:
        raise ValueError(f'{MOIRAI_ATTENTION_ENV} must be one of {", ".join(MOIRAI_ATTENTION_MODES)}; got {value!r}')
    return value


def resolve_attention_config(execution: str, precision: str | None, environ=None, *,
                             continuous: bool = False) -> tuple[str, str | None]:
    """Require eager FP32 for univariate attention and return the mode and precision."""
    from vtsfm.config import FORECAST_BATCH_ROWS_ENV

    environ = os.environ if environ is None else environ
    eligible = execution == 'eager' and precision in (None, 'fp32') and not continuous
    attention = resolve_attention_mode(environ, default='univariate' if eligible else 'upstream')
    graph = forecast_graph_mode(environ)
    rows = environ.get(FORECAST_BATCH_ROWS_ENV, '0')
    if graph == 'mixed':
        if not eligible or rows != str(MIXED_GRAPH_ROWS):
            raise ValueError('Moirai mixed CUDA graphs require eager FP32 whole forecasts and eight batch rows')
        precision = 'fp32'
    elif graph == 'fixed' and (not eligible or attention != 'univariate' or rows != '0'):
        raise ValueError('Moirai whole-forecast CUDA graphs require independent eager FP32 forecasts '
                         'with univariate attention')
    if attention == 'univariate':
        if not eligible:
            raise ValueError(f'{MOIRAI_ATTENTION_ENV}=univariate requires eager execution and FP32 precision for whole forecasts. '
                             f'Use {MOIRAI_ATTENTION_ENV}=upstream for compiled, BF16, or TF32 forecasts.')
        precision = 'fp32'
    return attention, precision
