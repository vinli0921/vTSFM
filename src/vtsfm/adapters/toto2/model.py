"""Toto pooling adapter for whole forecasts and opt-in forecast blocks."""

import os

from vllm.multimodal import MULTIMODAL_REGISTRY
from vtsfm.adapters.multimodal import ForecastInputBuilder, ForecastMultiModalProcessor, ForecastProcessingInfo
from vtsfm.adapters.pooling import ForecastModel
from vtsfm.compilation import execution_mode
from vtsfm.config import FORECAST_BATCH_ROWS_ENV
from vtsfm.precision import PRECISION_ENV, TF32_OVERRIDE_ENV
from vtsfm.stepping import CONTINUOUS_ENV, block_graph_enabled, validate_block_configuration

from .graph_config import (
    FUSED_GRAPH_ROWS, FUSED_GRAPH_SLOTS, GRAPH_SCALING_MODE, GRAPH_SHAPE_ENV,
    dynamic_graph_limit, dynamic_graph_shape, dynamic_graph_warm_shapes, parse_graph_shape, validate_graph_execution, validate_graph_shape,
)
from .runtime import TotoRuntime
from .spec import BLOCK_GRAPH_ENV, FORECAST_SETTINGS, TOTO2, unit_scaling_mode
from .admission import forecast_cost


@MULTIMODAL_REGISTRY.register_processor(
    ForecastMultiModalProcessor, info=ForecastProcessingInfo, dummy_inputs=ForecastInputBuilder,
)
class VTSFMTotoForForecasting(ForecastModel):
    runtime_class = TotoRuntime
    settings = FORECAST_SETTINGS
    batch_spec = TOTO2
    admission_cost = staticmethod(forecast_cost)

    def __init__(self, *, vllm_config, prefix=''):
        continuous = os.environ.get(CONTINUOUS_ENV) == '1'
        shape = parse_graph_shape(os.environ.get(GRAPH_SHAPE_ENV))
        if continuous:
            if shape is not None:
                raise ValueError('Toto whole-forecast CUDA graphs cannot be combined with forecast-block scheduling')
            validate_block_configuration(vllm_config)
            if block_graph_enabled(BLOCK_GRAPH_ENV) and (
                    vllm_config.model_config.enable_sleep_mode
                    or vllm_config.lora_config is not None
                    or vllm_config.weight_transfer_config is not None):
                raise ValueError('Toto block CUDA graphs require fixed weights and no sleep mode')
        if shape is not None:
            validate_graph_execution(os.environ.get(PRECISION_ENV), execution_mode())
            model_config = vllm_config.model_config
            scaling_mode = unit_scaling_mode(os.environ)
            if (os.environ.get(PRECISION_ENV) != 'fp32'
                    or os.environ.get(TF32_OVERRIDE_ENV) != '0'
                    or scaling_mode != GRAPH_SCALING_MODE):
                raise ValueError('Toto CUDA graphs require FP32, TF32 disabled and stride-aware scaling')
            if (not model_config.enforce_eager or model_config.enable_sleep_mode
                    or vllm_config.scheduler_config.async_scheduling or vllm_config.use_v2_model_runner
                    or vllm_config.parallel_config.data_parallel_size != 1
                    or vllm_config.lora_config is not None or vllm_config.weight_transfer_config is not None):
                raise ValueError('Toto CUDA graphs require synchronous V1 pooling with fixed weights and no sleep mode')
            if shape == 'dynamic':
                parallel = vllm_config.parallel_config
                if (model_config.runner_type != 'pooling' or parallel.worker_cls != 'vtsfm.worker.ForecastWorker'
                        or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
                        or vllm_config.speculative_config is not None):
                    raise ValueError('Toto dynamic CUDA graphs require ForecastWorker on one GPU')
            if shape == 'fused':
                parallel = vllm_config.parallel_config
                if (vllm_config.scheduler_config.max_num_seqs != FUSED_GRAPH_SLOTS
                        or os.environ.get(FORECAST_BATCH_ROWS_ENV) != str(FUSED_GRAPH_ROWS)
                        or model_config.runner_type != 'pooling' or parallel.worker_cls != 'vtsfm.worker.ForecastWorker'
                        or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
                        or vllm_config.speculative_config is not None):
                    raise ValueError('Toto fused CUDA graphs require ForecastWorker on one GPU, '
                                     'four slots and a 16-row fusion limit')
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if shape is not None:
            from .graph_serving import TotoForecastGraph

            validate_graph_shape(shape, self.forecast_limits)
            dynamic_shape = None
            if shape == 'dynamic':
                from functools import partial
                from vtsfm.adapters.execution_batch import context_fusion_enabled, horizon_fusion_enabled

                fusion = dict(fuse_contexts=context_fusion_enabled(TOTO2, os.environ),
                              fuse_horizons=horizon_fusion_enabled(TOTO2, os.environ))
                dynamic_shape = partial(dynamic_graph_shape, limits=self.forecast_limits, **fusion)
                warm_shapes = dynamic_graph_warm_shapes(self.forecast_limits, os.environ, **fusion)
            self.runtime.fixed_forecast = (
                TotoForecastGraph(shape, dynamic_shape, dynamic_graph_limit(os.environ), warm_shapes=warm_shapes)
                if shape == 'dynamic' else TotoForecastGraph(shape))
        if continuous:
            from vtsfm.block_pooling import BlockExecutor, BlockForecastPooler
            from .stepping import TotoStepper

            self.stepper = TotoStepper(self.runtime)
            self.block_executor = BlockExecutor(self.stepper, self.forecast_limits,
                forecast_cost, self.settings.quantiles, self.forecast_batch_rows)
            self.pooler = BlockForecastPooler(self.block_executor)

    def warm_fixed_forecast(self):
        if self.runtime.fixed_forecast is not None:
            self.runtime.fixed_forecast.warm(self.runtime)

    def close_fixed_forecast(self):
        try:
            if self.runtime.fixed_forecast is not None:
                self.runtime.fixed_forecast.close()
        finally:
            stepper = getattr(self, 'stepper', None)
            if stepper is not None:
                stepper.close()

    def fixed_forecast_snapshot(self):
        owner = self.runtime.fixed_forecast
        if owner is None:
            return {'mode': 'eager', 'shape': None, 'setup': None,
                    'capture_attempts': 0, 'graph_replays': 0, 'fallbacks': 0}
        return owner.snapshot()
