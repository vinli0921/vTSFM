"""Check direct vLLM worker launches without loading CUDA or model weights."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_stepping import _load_isolated
from vtsfm.adapters.moirai2.admission import DEFAULT_LIMITS
from vtsfm.adapters.moirai2.spec import FORECAST_GRAPH_ENV


@pytest.fixture
def worker(monkeypatch):
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True, runner_type='pooling', enable_sleep_mode=False),
        scheduler_config=SimpleNamespace(async_scheduling=False, max_num_seqs=1),
        parallel_config=SimpleNamespace(worker_cls='vtsfm.worker.ForecastWorker', tensor_parallel_size=1,
                                        pipeline_parallel_size=1, data_parallel_size=1),
        use_v2_model_runner=False, speculative_config=None, lora_config=None, weight_transfer_config=None,
    )
    monkeypatch.setenv(FORECAST_GRAPH_ENV, '1')
    monkeypatch.setenv('VTSFM_PRECISION', 'fp32')
    monkeypatch.setenv('NVIDIA_TF32_OVERRIDE', '0')
    monkeypatch.setenv('VTSFM_MOIRAI_ATTENTION', 'univariate')
    monkeypatch.setenv('VTSFM_FORECAST_EXECUTION', 'eager')
    monkeypatch.delenv('VTSFM_CONTINUOUS_BATCHING', raising=False)
    monkeypatch.delenv('VTSFM_FORECAST_BATCH_ROWS', raising=False)
    load = Mock(return_value=SimpleNamespace(fixed_forecast=None))
    graph = Mock()

    class BaseForecastModel:
        def __init__(self, *, vllm_config, prefix=''):
            self.forecast_limits = DEFAULT_LIMITS
            self.runtime = load()

    registry = SimpleNamespace(register_processor=lambda *a, **kw: (lambda cls: cls))
    monkeypatch.setitem(sys.modules, 'vllm.multimodal', SimpleNamespace(MULTIMODAL_REGISTRY=registry))
    monkeypatch.setitem(sys.modules, 'vtsfm.adapters.multimodal', SimpleNamespace(
        ForecastInputBuilder=object, ForecastMultiModalProcessor=object, ForecastProcessingInfo=object))
    monkeypatch.setitem(sys.modules, 'vtsfm.adapters.pooling', SimpleNamespace(ForecastModel=BaseForecastModel))
    monkeypatch.setitem(sys.modules, 'vtsfm.adapters.moirai2.runtime', SimpleNamespace(MoiraiRuntime=object))
    monkeypatch.setitem(sys.modules, 'vtsfm.adapters.moirai2.forecast_graph', SimpleNamespace(MoiraiForecastGraph=graph))
    module = _load_isolated('worker_model', 'src/vtsfm/adapters/moirai2/model.py', package='vtsfm.adapters.moirai2')
    return module.VTSFMMoiraiForForecasting, config, load, graph


@pytest.mark.parametrize('key, value', [
    ('scheduler_config.max_num_seqs', 2),
    ('scheduler_config.async_scheduling', True),
    ('model_config.enforce_eager', False),
    ('model_config.runner_type', 'generate'),
    ('model_config.enable_sleep_mode', True),
    ('parallel_config.worker_cls', 'auto'),
    ('parallel_config.tensor_parallel_size', 2),
    ('parallel_config.pipeline_parallel_size', 2),
    ('parallel_config.data_parallel_size', 2),
    ('use_v2_model_runner', True),
    ('speculative_config', object()),
    ('lora_config', object()),
    ('weight_transfer_config', object()),
])
def test_graph_worker_rejects_incompatible_vllm_config_before_load(worker, key, value):
    model, config, load, _ = worker
    section, _, field = key.rpartition('.')
    setattr(getattr(config, section) if section else config, field, value)
    with pytest.raises(ValueError, match='synchronous V1 pooling'):
        model(vllm_config=config)
    load.assert_not_called()


@pytest.mark.parametrize('key, value', [
    ('VTSFM_CONTINUOUS_BATCHING', '1'),
    ('VTSFM_FORECAST_BATCH_ROWS', '5'),
    ('VTSFM_FORECAST_EXECUTION', 'compile'),
    ('VTSFM_PRECISION', 'tf32'),
    ('VTSFM_MOIRAI_ATTENTION', 'upstream'),
    ('NVIDIA_TF32_OVERRIDE', '1'),
])
def test_graph_worker_rejects_incompatible_execution_before_load(worker, monkeypatch, key, value):
    model, config, load, _ = worker
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match='Moirai .*CUDA graphs'):
        model(vllm_config=config)
    load.assert_not_called()


def test_graph_worker_owns_one_graph(worker):
    model, config, _, graph = worker
    instance = model(vllm_config=config)
    graph.assert_called_once_with(mode='fixed')
    owner = graph.return_value
    assert instance.runtime.fixed_forecast is owner
    owner.warm.assert_not_called()
    instance.warm_fixed_forecast()
    owner.warm.assert_called_once_with(instance.runtime)
    assert instance.fixed_forecast_snapshot() is owner.snapshot.return_value
    instance.close_fixed_forecast()
    owner.close.assert_called_once_with()


def test_eager_worker_skips_graph(worker, monkeypatch):
    model, config, _, graph = worker
    monkeypatch.delenv(FORECAST_GRAPH_ENV)
    config.scheduler_config.max_num_seqs = 4
    instance = model(vllm_config=config)
    instance.warm_fixed_forecast()
    assert instance.fixed_forecast_snapshot() == {
        'mode': 'eager', 'calls': 0, 'capture_attempts': 0, 'graph_replays': 0, 'fallbacks': 0}
    instance.close_fixed_forecast()
    graph.assert_not_called()


def test_mixed_graph_worker_accepts_upstream_attention(worker, monkeypatch):
    model, config, _, graph = worker
    monkeypatch.setenv(FORECAST_GRAPH_ENV, 'mixed')
    monkeypatch.setenv('VTSFM_MOIRAI_ATTENTION', 'upstream')
    monkeypatch.setenv('VTSFM_FORECAST_BATCH_ROWS', '8')
    config.scheduler_config.max_num_seqs = 4
    instance = model(vllm_config=config)
    graph.assert_called_once_with(mode='mixed')
    assert instance.runtime.fixed_forecast is graph.return_value


@pytest.mark.parametrize('slots, rows', [(1, '8'), (4, '0'), (4, '16')])
@pytest.mark.parametrize('mode', ['mixed', 'fused'])
def test_batched_graph_worker_rejects_wrong_scheduling_limits_before_load(worker, monkeypatch, slots, rows, mode):
    model, config, load, _ = worker
    monkeypatch.setenv(FORECAST_GRAPH_ENV, mode)
    monkeypatch.setenv('VTSFM_FORECAST_BATCH_ROWS', rows)
    config.scheduler_config.max_num_seqs = slots
    with pytest.raises(ValueError, match='Moirai .*CUDA graphs'):
        model(vllm_config=config)
    load.assert_not_called()


def test_fused_graph_worker_requires_optimized_attention(worker, monkeypatch):
    model, config, load, graph = worker
    config.scheduler_config.max_num_seqs = 4
    monkeypatch.setenv(FORECAST_GRAPH_ENV, 'fused')
    monkeypatch.setenv('VTSFM_FORECAST_BATCH_ROWS', '8')
    monkeypatch.setenv('VTSFM_MOIRAI_ATTENTION', 'upstream')
    with pytest.raises(ValueError, match='univariate'):
        model(vllm_config=config)
    load.assert_not_called()
    monkeypatch.setenv('VTSFM_MOIRAI_ATTENTION', 'univariate')
    instance = model(vllm_config=config)
    graph.assert_called_once_with(mode='fused')
    assert instance.runtime.fixed_forecast is graph.return_value
