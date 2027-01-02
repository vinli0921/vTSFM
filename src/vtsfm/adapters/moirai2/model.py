"""Moirai pooling adapter for whole forecasts and opt-in forecast blocks."""

import os

from vllm.multimodal import MULTIMODAL_REGISTRY
from vtsfm.adapters.multimodal import ForecastInputBuilder, ForecastMultiModalProcessor, ForecastProcessingInfo
from vtsfm.adapters.pooling import ForecastModel
from vtsfm.compilation import execution_mode
from vtsfm.precision import PRECISION_ENV, TF32_OVERRIDE_ENV
from vtsfm.stepping import CONTINUOUS_ENV, block_graph_enabled, validate_block_configuration
from .runtime import MoiraiRuntime
from .spec import (
    BLOCK_GRAPH_ENV, FORECAST_SETTINGS, BATCHED_GRAPH_SLOTS, MOIRAI2, dynamic_graph_limit, forecast_graph_mode,
    resolve_attention_config, validate_forecast_graph_admission,
)
from .admission import forecast_cost


def _validate_graph_worker(config, continuous, *, mode):
    precision = os.environ.get(PRECISION_ENV)
    resolve_attention_config(execution_mode(), precision, continuous=continuous)
    if precision != 'fp32' or os.environ.get(TF32_OVERRIDE_ENV) != '0':
        raise ValueError('Moirai CUDA graphs require explicit FP32 with TF32 disabled')
    scheduler = config.scheduler_config
    model = config.model_config
    parallel = config.parallel_config
    # Dynamic graphs follow whatever the scheduler groups into one call.
    slots = scheduler.max_num_seqs if mode in ('dynamic', 'pass') else 1 if mode == 'fixed' else BATCHED_GRAPH_SLOTS
    if (scheduler.max_num_seqs != slots or scheduler.async_scheduling or config.use_v2_model_runner
            or not model.enforce_eager or model.runner_type != 'pooling' or model.enable_sleep_mode
            or parallel.worker_cls != 'vtsfm.worker.ForecastWorker'
            or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1 or config.speculative_config is not None
            or config.lora_config is not None or config.weight_transfer_config is not None):
        raise ValueError('Moirai CUDA graphs require synchronous V1 pooling with ForecastWorker, '
                         f'max_num_seqs={slots}, one GPU, fixed weights and no sleep mode')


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
        graph = forecast_graph_mode()
        if graph:
            _validate_graph_worker(vllm_config, continuous, mode=graph)
        if continuous:
            validate_block_configuration(vllm_config)
            if block_graph_enabled(BLOCK_GRAPH_ENV) and (
                    vllm_config.model_config.enable_sleep_mode
                    or vllm_config.lora_config is not None
                    or vllm_config.weight_transfer_config is not None):
                raise ValueError('Moirai block CUDA graphs require fixed weights and no sleep mode')
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if graph:
            validate_forecast_graph_admission(self.forecast_limits, mode=graph)
            if graph == 'pass':
                from .pass_graph import MoiraiPassGraph

                self.runtime.fixed_forecast = MoiraiPassGraph()
            else:
                from .forecast_graph import MoiraiForecastGraph

                options = {'limit': dynamic_graph_limit()} if graph == 'dynamic' else {}
                self.runtime.fixed_forecast = MoiraiForecastGraph(mode=graph, **options)
        elif continuous:
            from vtsfm.block_pooling import BlockExecutor, BlockForecastPooler
            from .stepping import MoiraiStepper

            self.stepper = MoiraiStepper(self.runtime)
            self.block_executor = BlockExecutor(self.stepper, self.forecast_limits,
                forecast_cost, self.settings.quantiles, self.forecast_batch_rows)
            self.pooler = BlockForecastPooler(self.block_executor)

    def warm_fixed_forecast(self):
        if self.runtime.fixed_forecast is not None:
            self.runtime.fixed_forecast.warm(self.runtime)

    def close_fixed_forecast(self):
        stepper = getattr(self, 'stepper', None)
        if stepper is not None:
            stepper.close()
        elif self.runtime.fixed_forecast is not None:
            self.runtime.fixed_forecast.close()

    def fixed_forecast_snapshot(self):
        owner = self.runtime.fixed_forecast
        if owner is None:
            return {'mode': 'eager', 'calls': 0, 'capture_attempts': 0, 'graph_replays': 0, 'fallbacks': 0}
        return owner.snapshot()
