"""Moirai pooling adapter for whole forecasts and opt-in forecast blocks."""

import os

from vllm.multimodal import MULTIMODAL_REGISTRY
from vtsfm.adapters.multimodal import ForecastInputBuilder, ForecastMultiModalProcessor, ForecastProcessingInfo
from vtsfm.adapters.pooling import ForecastModel
from vtsfm.stepping import CONTINUOUS_ENV, block_graph_enabled, validate_block_configuration
from .runtime import MoiraiRuntime
from .spec import BLOCK_GRAPH_ENV, FORECAST_SETTINGS, MOIRAI2
from .admission import forecast_cost


@MULTIMODAL_REGISTRY.register_processor(
    ForecastMultiModalProcessor, info=ForecastProcessingInfo, dummy_inputs=ForecastInputBuilder,
)
class VTSFMMoiraiForForecasting(ForecastModel):
    runtime_class = MoiraiRuntime
    settings = FORECAST_SETTINGS
    batch_spec = MOIRAI2
    admission_cost = staticmethod(forecast_cost)

    def __init__(self, *, vllm_config, prefix=''):
        continuous = os.environ.get(CONTINUOUS_ENV) == '1'
        if continuous:
            validate_block_configuration(vllm_config)
            if block_graph_enabled(BLOCK_GRAPH_ENV) and (
                    vllm_config.model_config.enable_sleep_mode
                    or vllm_config.lora_config is not None
                    or vllm_config.weight_transfer_config is not None):
                raise ValueError('Moirai block CUDA graphs require fixed weights and no sleep mode')
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if continuous:
            from vtsfm.block_pooling import BlockExecutor, BlockForecastPooler
            from .stepping import MoiraiStepper

            self.stepper = MoiraiStepper(self.runtime)
            self.block_executor = BlockExecutor(self.stepper, self.forecast_limits,
                forecast_cost, self.settings.quantiles, self.forecast_batch_rows)
            self.pooler = BlockForecastPooler(self.block_executor)

    def close_fixed_forecast(self):
        stepper = getattr(self, 'stepper', None)
        if stepper is not None:
            stepper.close()
