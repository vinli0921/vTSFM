"""Pinned Toto checkpoint and pooling settings."""

from dataclasses import replace
import json
from vtsfm.adapters.base import AdapterSpec, FORECAST_VLLM_ARGS
from vtsfm.adapters.forecast import ForecastSettings
from vtsfm.execution import ExecutionCapabilities
from .admission import DEFAULT_LIMITS

MODEL_ID = 'Datadog/Toto-2.0-313m'
MODEL_REVISION = 'a7bab288f5e95f8606f8306f86659357e1c001ef'
FORECAST_SETTINGS = ForecastSettings(
    max_context=8192, max_horizon=1024,
    quantiles=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    default_horizon=96, default_quantiles=(0.1, 0.5, 0.9),
)
DECODE_BLOCK_SIZE = 768
PATCH_SIZE = 32  # GPU tests check this config.json value against the pinned model.
COMPILE_SCOPE_ENV = 'VTSFM_TOTO_COMPILE_SCOPE'
UNIT_SCALING_ENV = 'VTSFM_TOTO_FAST_UNIT_SCALING'
BLOCK_GRAPH_ENV = 'VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH'
BLOCK_GRAPH_SHAPE = (2, 512, 1024)


def unit_scaling_mode(environment):
    """Resolve the inference shim setting and reject unknown overrides."""
    mode = environment.get(UNIT_SCALING_ENV, 'stride-aware')
    supported = ('0', '1', 'native-layout', 'stride-aware')
    if mode not in supported:
        raise ValueError(f'{UNIT_SCALING_ENV} must be one of {", ".join(supported)}, got {mode!r}')
    return mode


def compile_scope(environment, execution, precision):
    """Select the transformer core or the experimental FP32 whole forecast for compilation."""
    scope = environment.get(COMPILE_SCOPE_ENV, 'core')
    if scope not in ('core', 'whole'):
        raise ValueError(f'{COMPILE_SCOPE_ENV} must be core or whole, got {scope!r}')
    if scope == 'whole' and (execution != 'compile' or precision not in (None, 'fp32')):
        raise ValueError('Toto whole compilation requires --forecast-execution compile and FP32')
    return scope


TOTO2 = AdapterSpec(
    name='toto2', model_id=MODEL_ID, model_revision=MODEL_REVISION,
    architectures=('VTSFMTotoForForecasting',),
    model_class='vtsfm.adapters.toto2.model:VTSFMTotoForForecasting',
    io_processor_class='vtsfm.adapters.toto2.io_processor.TotoIOProcessor',
    upstream_io_plugin=None,
    native_server_module=None,
    vllm_args=FORECAST_VLLM_ARGS + (
        '--hf-overrides', json.dumps({'architectures': ['VTSFMTotoForForecasting']}),
    ),
    supports_group_attention=True,
    admission_limits=DEFAULT_LIMITS,
    # The wider A100 profile covers 16 maximum-size requests in one worker step.
    eager_fp32_admission_ceiling=replace(
        DEFAULT_LIMITS,
        max_scheduled_requests=16,
        max_forward_bytes=88_081_408,
    ),
    wide_admission_precisions=('fp32', 'tf32', 'bf16'),
    admission_cost='vtsfm.adapters.toto2.admission:forecast_cost',
    execution_capabilities=ExecutionCapabilities(
        max_context=FORECAST_SETTINGS.max_context, max_horizon=FORECAST_SETTINGS.max_horizon,
        quantiles=FORECAST_SETTINGS.quantiles, input_patch_size=PATCH_SIZE,
        output_block_size=DECODE_BLOCK_SIZE, supports_point_forecast=False,
        supports_block_stepping=True,
        execution_options=(('decode_block_size', str(DECODE_BLOCK_SIZE)),),
    ),
)
