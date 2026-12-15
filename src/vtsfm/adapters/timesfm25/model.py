"""Serve TimesFM through vLLM pooling in whole forecasts or 128-point blocks."""

import os

from vllm.multimodal import MULTIMODAL_REGISTRY
from vtsfm.adapters.multimodal import ForecastInputBuilder, ForecastMultiModalProcessor, ForecastProcessingInfo
from vtsfm.adapters.pooling import ForecastModel
from .runtime import TimesFMRuntime
from .spec import FORECAST_SETTINGS, TIMESFM25
from .admission import forecast_cost
from .graph_config import (
    FORECAST_MODE_ENV, FORECAST_MODES, FORECAST_SHAPE_ENV, FUSED_GRAPH_SHAPE, resolve_fixed_forecast_shape,
    validate_fixed_forecast_admission,
)
from vtsfm.stepping import CONTINUOUS_ENV, validate_block_configuration


@MULTIMODAL_REGISTRY.register_processor(
    ForecastMultiModalProcessor, info=ForecastProcessingInfo, dummy_inputs=ForecastInputBuilder,
)
class VTSFMTimesFMForForecasting(ForecastModel):
    runtime_class = TimesFMRuntime
    settings = FORECAST_SETTINGS
    batch_spec = TIMESFM25
    admission_cost = staticmethod(forecast_cost)

    def __init__(self, *, vllm_config, prefix=''):
        continuous = os.environ.get(CONTINUOUS_ENV) == '1'
        mode = os.environ.get(FORECAST_MODE_ENV)
        if continuous:
            validate_block_configuration(vllm_config)
        if mode is not None:
            if mode not in FORECAST_MODES:
                raise ValueError('TimesFM forecast mode requires a known mode')
            shape = resolve_fixed_forecast_shape(mode, os.environ.get(FORECAST_SHAPE_ENV))
            scheduler = vllm_config.scheduler_config
            model_config = vllm_config.model_config
            max_slots = shape[0] if shape == FUSED_GRAPH_SHAPE else 1
            if (continuous or not 1 <= scheduler.max_num_seqs <= max_slots
                    or scheduler.async_scheduling or not model_config.enforce_eager
                    or model_config.enable_sleep_mode or vllm_config.use_v2_model_runner
                    or vllm_config.parallel_config.data_parallel_size != 1
                    or vllm_config.lora_config is not None
                    or vllm_config.weight_transfer_config is not None):
                raise ValueError(f'TimesFM forecast mode requires synchronous V1 pooling with at most '
                                 f'{max_slots} slot(s), eager runner, fixed weights and no sleep mode')
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if mode is not None:
            if self.forecast_batch_rows and shape != FUSED_GRAPH_SHAPE:
                raise ValueError('TimesFM forecast mode requires whole forecasts in one slot')
            from .graph_serving import ServingFixedForecast

            validate_fixed_forecast_admission(self.forecast_limits, shape)
            self.runtime.fixed_forecast = ServingFixedForecast(mode, shape)
        if continuous:
            from vtsfm.block_pooling import BlockExecutor, BlockForecastPooler
            from .stepping import TimesFMStepper

            self.stepper = TimesFMStepper(self.runtime)
            self.block_executor = BlockExecutor(self.stepper, self.forecast_limits,
                forecast_cost, self.settings.quantiles, self.forecast_batch_rows)
            self.pooler = BlockForecastPooler(self.block_executor)

    def warm_fixed_forecast(self):
        if self.runtime.fixed_forecast is not None:
            self.runtime.fixed_forecast.warm(self.runtime)

    def warm_eager_forecast(self):
        if self.runtime.eager_patch_statistics:
            import torch

            device = next(self.runtime.model.parameters()).device
            if device.type == 'cuda' and torch.cuda.get_device_capability(device) == (8, 0):
                from .patch_statistics import warm_eager_patch_statistics

                warm_eager_patch_statistics(device)

    def close_fixed_forecast(self):
        if self.runtime.fixed_forecast is not None:
            self.runtime.fixed_forecast.close()

    def fixed_forecast_snapshot(self):
        policy = self.runtime.fixed_forecast
        if policy is None:
            import torch

            device = next(self.runtime.model.parameters()).device
            capability = list(torch.cuda.get_device_capability(device)) if device.type == 'cuda' else None
            return {'mode': 'default', 'flip_layout': self.runtime.flip_layout, 'device_capability': capability,
                    'calls': 0, 'fallbacks': 0, 'graph_replays': 0,
                    'capture_attempts': 0, 'setup': None, 'shape': None, 'fixed_pool_bytes': 0, 'leased_cache_bytes': 0}
        return policy.snapshot()
