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
MIXED_GRAPH_HORIZON = 1024
BATCHED_GRAPH_SLOTS = 4
BATCHED_GRAPH_ROWS = 8
# Experimental dynamic mode: capture a call shape after this many eager calls
# and keep the most recently used graphs.
DYNAMIC_GRAPH_HITS = 2
DYNAMIC_GRAPH_LIMIT = 32
DYNAMIC_GRAPH_LIMIT_ENV = 'VTSFM_MOIRAI_FORECAST_GRAPH_LIMIT'
# Optional shapes to capture at startup, in the ROWSxWIDTHxHORIZON form of the
# snapshot's replays_by_shape, comma-separated, for example 1x512x96,2x1024x128.
DYNAMIC_GRAPH_WARM_ENV = 'VTSFM_MOIRAI_FORECAST_GRAPH_WARM'
# A capture runs inside a request. While calls arrive back to back (less than
# this many seconds since the last call ended), wait for more hits first.
DYNAMIC_GRAPH_IDLE_SECONDS = 0.02
DYNAMIC_GRAPH_BUSY_HITS = 8
# Skip a capture that would leave less than this much free GPU memory.
DYNAMIC_GRAPH_FREE_BYTES = 2 * 1024**3
GRAPH_SHAPES = {
    'dynamic': (),
    'fixed': (FORECAST_GRAPH_SHAPE,),
    'mixed': tuple((rows, 512, MIXED_GRAPH_HORIZON) for rows in (2, 4, 6, 8)),
    'fused': tuple((rows, 2048, 96) for rows in range(1, BATCHED_GRAPH_SLOTS + 1)),
}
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
    if value not in ('0', '1', 'mixed', 'fused', 'dynamic'):
        raise ValueError(f'{FORECAST_GRAPH_ENV} must be 0 or 1 or mixed or fused or dynamic')
    return {'0': None, '1': 'fixed'}.get(value, value)


def dynamic_graph_limit(environ=None):
    value = (os.environ if environ is None else environ).get(DYNAMIC_GRAPH_LIMIT_ENV)
    if value is None:
        return DYNAMIC_GRAPH_LIMIT
    if not value.isascii() or not value.isdecimal() or not 1 <= int(value) <= 64:
        raise ValueError(f'{DYNAMIC_GRAPH_LIMIT_ENV} must be an integer from 1 to 64')
    return int(value)


def dynamic_graph_warm_shapes(limits, environ=None):
    """Parse the dynamic startup capture list without importing Torch; return () when unset.

    Each entry is a dynamic cache key: rows, context width and horizon, with width and
    horizon on the 16-point patch grid, and the whole shape within the admission limits.
    """
    environ = os.environ if environ is None else environ
    value = environ.get(DYNAMIC_GRAPH_WARM_ENV, '').strip()
    if not value:
        return ()
    if forecast_graph_mode(environ) != 'dynamic':
        raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} requires {FORECAST_GRAPH_ENV}=dynamic')
    shapes = []
    for entry in value.split(','):
        parts = entry.strip().split('x')
        if len(parts) != 3 or not all(part.isascii() and part.isdecimal() and int(part) > 0 for part in parts):
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry.strip()!r} must be ROWSxWIDTHxHORIZON '
                             'with positive integers, for example 1x512x96')
        shape = tuple(map(int, parts))
        if shape[1] % PATCH_SIZE or shape[2] % PATCH_SIZE:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry.strip()!r} needs a width and horizon '
                             f'that are multiples of {PATCH_SIZE}')
        try:
            limits.validate_request(forecast_cost(*shape))
        except ValueError as error:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry.strip()!r} exceeds the admission limits: {error}')
        if shape in shapes:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} lists {entry.strip()!r} twice')
        shapes.append(shape)
    limit = dynamic_graph_limit(environ)
    if len(shapes) > limit:
        raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} lists {len(shapes)} shapes, more than the graph limit {limit}')
    return tuple(shapes)


def validate_forecast_graph_admission(limits, mode):
    # The wider eager profile excludes the resident graph pool.
    for field in fields(DEFAULT_LIMITS):
        if getattr(limits, field.name) > getattr(DEFAULT_LIMITS, field.name):
            raise ValueError(f'Moirai CUDA graphs require the default numerical admission ceiling ({field.name})')
    if mode == 'dynamic':
        # Dynamic graphs capture only calls that already passed admission.
        return
    rows, width, horizon = GRAPH_SHAPES[mode][-1]
    if mode == 'fused':
        # The largest capture must fit a model call even with a one-row request limit.
        cost = forecast_cost(1, width, horizon)
        limits.validate_request(cost)
        if limits.execution_row_cap(cost.work_units) < rows:
            raise ValueError('Moirai fused CUDA graphs require capacity for four execution rows')
    else:
        limits.validate_request(forecast_cost(rows, width, horizon))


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
    if graph == 'dynamic':
        if not eligible:
            raise ValueError('Moirai dynamic CUDA graphs require eager FP32 whole forecasts')
        precision = 'fp32'
    elif graph in ('mixed', 'fused'):
        if not eligible or rows != str(BATCHED_GRAPH_ROWS):
            raise ValueError(f'Moirai {graph} CUDA graphs require eager FP32 whole forecasts and eight batch rows')
        if graph == 'fused' and attention != 'univariate':
            raise ValueError('Moirai fused CUDA graphs require univariate attention')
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
