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


def test_dynamic_graph_worker_keeps_its_slots_and_reads_the_graph_limit(worker, monkeypatch):
    model, config, _, graph = worker
    monkeypatch.setenv(FORECAST_GRAPH_ENV, 'dynamic')
    monkeypatch.setenv('VTSFM_FORECAST_BATCH_ROWS', '8')
    monkeypatch.setenv('VTSFM_MOIRAI_FORECAST_GRAPH_LIMIT', '5')
    config.scheduler_config.max_num_seqs = 4
    model(vllm_config=config)
    graph.assert_called_once_with(mode='dynamic', limit=5, warm_shapes=())
    # The startup list uses the snapshot's shape names and is validated before the graph exists.
    monkeypatch.setenv('VTSFM_MOIRAI_FORECAST_GRAPH_WARM', '1x512x96, 2x1024x128')
    model(vllm_config=config)
    assert graph.call_args.kwargs['warm_shapes'] == ((1, 512, 96), (2, 1024, 128))
    monkeypatch.setenv('VTSFM_MOIRAI_FORECAST_GRAPH_WARM', '1x500x96')
    with pytest.raises(ValueError, match='multiples of 16'):
        model(vllm_config=config)
    monkeypatch.delenv('VTSFM_MOIRAI_FORECAST_GRAPH_WARM')
    monkeypatch.setenv('VTSFM_MOIRAI_FORECAST_GRAPH_LIMIT', '65')
    with pytest.raises(ValueError, match='integer from 1 to 64'):
        model(vllm_config=config)


def _dynamic_graph(monkeypatch, limit, clock=None, free=8 * 1024**3, warm_shapes=()):
    """Load the graph router with stub captures, without uni2ts or CUDA."""
    import itertools

    torch = pytest.importorskip('torch')

    monkeypatch.setitem(sys.modules, 'vtsfm.adapters.moirai2.attention', SimpleNamespace(fixed_attention=None))
    monkeypatch.setitem(sys.modules, 'vtsfm.adapters.moirai2.stepping',
                        SimpleNamespace(LengthGroup=None, validate_decoder=None))
    module = _load_isolated('dynamic_forecast_graph', 'src/vtsfm/adapters/moirai2/forecast_graph.py',
                            package='vtsfm.adapters.moirai2')
    built = []

    class Capture:
        def __init__(self, runtime, device, shape, warmups, stream=None):
            # Requests capture after eager calls (one warmup); startup captures use three.
            assert warmups in (1, 3)
            self.stream, self.warmups = stream, warmups
            if shape[1] == 96:
                raise torch.OutOfMemoryError('capture')
            self.shape, self.closed = shape, False
            built.append(shape)

        def replay(self, context, inputs=None):
            assert not self.closed
            self.inputs = inputs
            return (context[:, None, :1] + self.shape[2]).expand(-1, -1, self.shape[2])

        def close(self):
            self.closed = True

    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free, free))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    # By default every call follows an idle gap, so the third call of a shape captures.
    owner = module.MoiraiForecastGraph(mode='dynamic', limit=limit, clock=clock or itertools.count().__next__,
                                       capture_type=Capture, warm_shapes=warm_shapes,
                                       convert=lambda runtime, context, horizon: ('converted', context.size(1), horizon))
    with pytest.raises(RuntimeError, match='not initialized'):
        owner.try_forecast(torch.ones(1, 64), [64], 16)
    owner.runtime, owner.device, owner.setup = object(), 'cuda', {'seconds': 0.0, 'capture_seconds': 0.0}
    # Stand-in private streams: record which were created.
    owner.created = []

    def new_stream(device):
        owner.created.append(object())
        return owner.created[-1]

    owner.new_stream = new_stream
    return owner, built, torch


def test_dynamic_graph_captures_repeated_shapes_and_evicts_the_least_recent(monkeypatch):
    owner, built, torch = _dynamic_graph(monkeypatch, limit=2)
    context = torch.ones(3, 64)
    assert owner.try_forecast(context, [64] * 3, 16) is None
    assert owner.try_forecast(context, [64] * 3, 16) is None
    torch.testing.assert_close(owner.try_forecast(context, [64] * 3, 16), context[:, None, :1].expand(-1, -1, 16) + 16)
    assert built == [(3, 64, 16)]
    assert owner.captures[3, 64, 16].inputs == ('converted', 64, 16)
    # Padded histories never count toward a capture.
    for _ in range(4):
        assert owner.try_forecast(context, [64, 64, 48], 16) is None
    # Calls in the same patch counts share the graph through their own native inputs.
    result = owner.try_forecast(torch.ones(3, 50), [50] * 3, 9)
    assert result.shape == (3, 1, 9) and result.untyped_storage().nbytes() == result.numel() * 4
    assert owner.captures[3, 64, 16].inputs == ('converted', 50, 9)
    # A later call on the grid must not reuse the masks the off-grid call left behind.
    owner.try_forecast(context, [64] * 3, 16)
    assert owner.captures[3, 64, 16].inputs == ('converted', 64, 16)
    assert built == [(3, 64, 16)]
    for _ in range(3):
        owner.try_forecast(context, [64] * 3, 32)
    # With the cache full, the third shape captures on its ninth call and evicts the first.
    for _ in range(9):
        owner.try_forecast(context, [64] * 3, 48)
    assert built == [(3, 64, 16), (3, 64, 32), (3, 64, 48)]
    assert owner.try_forecast(context, [64] * 3, 16) is None
    # A capture that runs out of memory keeps its shape eager.
    for _ in range(10):
        assert owner.try_forecast(torch.ones(1, 96), [96], 16) is None
    snapshot = owner.snapshot()
    assert (snapshot['resident_graphs'], snapshot['evictions'], snapshot['failed_captures']) == (1, 2, 1)
    assert (snapshot['capture_attempts'], snapshot['graph_replays']) == (4, 5)
    captures = list(owner.captures.values())
    owner.close()
    assert all(capture.closed for capture in captures) and not owner.captures


def test_dynamic_graph_gives_live_captures_their_own_streams_and_reuses_closed_ones(monkeypatch):
    owner, built, torch = _dynamic_graph(monkeypatch, limit=2)
    captures = []
    # Two shapes capture on their third call; with the cache full, later shapes capture on their ninth.
    for width, calls in ((64, 3), (128, 3), (160, 9), (192, 9), (224, 9)):
        for _ in range(calls):
            owner.try_forecast(torch.ones(1, width), [width], 16)
        captures.append(owner.captures[1, width, 16])
        # Destroying a graph clears the cuBLAS workspace of its capture stream, so live captures never share one.
        live = [capture.stream for capture in owner.captures.values()]
        assert len(set(map(id, live))) == len(live)
    # The third capture reused the stream of the first, evicted just before it; at most limit + 1 streams exist.
    assert captures[0].closed and captures[2].stream is captures[0].stream
    assert len(owner.created) <= owner.limit + 1 and owner.snapshot()['private_streams'] == len(owner.created)
    owner.close()
    assert sorted(map(id, owner.free_streams)) == sorted(map(id, owner.created))


def test_dynamic_graph_returns_the_stream_of_a_failed_capture(monkeypatch):
    owner, built, torch = _dynamic_graph(monkeypatch, limit=2)
    for _ in range(3):
        assert owner.try_forecast(torch.ones(1, 96), [96], 16) is None
    # The stub capture runs out of memory at width 96: the shape stays eager and its stream is free again.
    assert len(owner.created) == 1 and owner.free_streams == owner.created and not owner.captures
    for _ in range(3):
        owner.try_forecast(torch.ones(1, 64), [64], 16)
    assert owner.captures[1, 64, 16].stream is owner.created[0] and len(owner.created) == 1


def test_dynamic_graph_full_cache_evicts_only_for_a_shape_on_its_ninth_call(monkeypatch):
    owner, built, torch = _dynamic_graph(monkeypatch, limit=2)
    for width in (64, 128):
        for _ in range(3):
            owner.try_forecast(torch.ones(1, width), [width], 16)
    assert built == [(1, 64, 16), (1, 128, 16)]
    # With the cache full, a third shape stays eager through its eighth call, even when idle.
    for _ in range(8):
        assert owner.try_forecast(torch.ones(1, 160), [160], 16) is None
    assert owner.snapshot()['deferred_captures'] == 6 and owner.snapshot()['evictions'] == 0
    assert owner.try_forecast(torch.ones(1, 160), [160], 16) is not None
    assert built[-1] == (1, 160, 16) and owner.snapshot()['evictions'] == 1


def test_dynamic_graph_defers_captures_while_busy_and_respects_free_memory(monkeypatch):
    now = [0.0]
    owner, built, torch = _dynamic_graph(monkeypatch, limit=4, clock=lambda: now[0])
    context = torch.ones(1, 64)
    # Back-to-back calls: the capture waits for the ninth hit.
    for _ in range(8):
        assert owner.try_forecast(context, [64], 16) is None
        owner.finished()
        now[0] += 0.001
    assert not built and owner.snapshot()['deferred_captures'] == 6
    assert owner.try_forecast(context, [64], 16) is not None
    # After an idle gap the third call captures.
    for _ in range(3):
        now[0] += 1.0
        result = owner.try_forecast(context, [64], 32)
        owner.finished()
    assert result is not None and built == [(1, 64, 16), (1, 64, 32)]

    low, built, _ = _dynamic_graph(monkeypatch, limit=4, free=1024**3)
    for _ in range(4):
        assert low.try_forecast(context, [64], 16) is None
    assert not built and low.snapshot()['capture_attempts'] == 0
    # Low free memory is not a failed capture: the shape is retried after the usual eager calls.
    assert low.snapshot()['failed_captures'] == 0 and low.snapshot()['low_memory_skips'] == 1


def test_dynamic_graph_keeps_captures_while_memory_is_short_and_retries_later(monkeypatch):
    owner, built, torch = _dynamic_graph(monkeypatch, limit=2)
    free = [8 * 1024**3]
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free[0], free[0]))
    for width in (64, 128):
        for _ in range(3):
            owner.try_forecast(torch.ones(1, width), [width], 16)
    resident = list(owner.captures)
    free[0] = 1024**3
    # Repeated retries of a new shape while memory is short never evict the resident captures.
    for _ in range(40):
        assert owner.try_forecast(torch.ones(1, 160), [160], 16) is None
    snapshot = owner.snapshot()
    assert list(owner.captures) == resident and snapshot['evictions'] == 0
    assert snapshot['low_memory_skips'] >= 2 and snapshot['failed_captures'] == 0
    assert snapshot['capture_attempts'] == 2
    # Once memory frees up, the shape captures after the usual calls, evicting the least recent capture.
    free[0] = 8 * 1024**3
    for _ in range(40):
        if owner.try_forecast(torch.ones(1, 160), [160], 16) is not None:
            break
    assert owner.snapshot()['evictions'] == 1 and (1, 160, 16) in owner.captures


def test_dynamic_graph_captures_the_startup_list_before_the_first_call(monkeypatch):
    owner, built, torch = _dynamic_graph(monkeypatch, limit=3, warm_shapes=((1, 64, 16), (3, 128, 32)))
    owner._capture_startup_shapes()
    assert built == [(1, 64, 16), (3, 128, 32)] and all(c.warmups == 3 for c in owner.captures.values())
    # The first request on a listed shape replays; partial patches map to the same key.
    assert owner.try_forecast(torch.ones(1, 64), [64], 16) is not None
    assert owner.try_forecast(torch.ones(3, 120), [120] * 3, 20) is not None
    snapshot = owner.snapshot()
    assert (snapshot['startup_captures'], snapshot['capture_attempts'], snapshot['graph_replays']) == (2, 2, 2)


def test_dynamic_graph_startup_list_is_lru_ordered_and_skips_out_of_memory(monkeypatch):
    # Width 96 runs out of memory in the stub: that shape stays eager, the others are captured.
    owner, built, torch = _dynamic_graph(monkeypatch, limit=3, warm_shapes=((1, 64, 16), (1, 96, 16), (1, 128, 16)))
    owner._capture_startup_shapes()
    assert list(owner.captures) == [(1, 64, 16), (1, 128, 16)] and (1, 96, 16) in owner.failed
    # The failed shape's stream went back to the free list and the next listed shape reused it.
    assert owner.snapshot()['failed_captures'] == 1 and len(owner.created) == 2 and not owner.free_streams
    # The list order is the LRU order: once the cache is full, a new shape on its ninth call evicts the first listed one.
    for _ in range(3):
        owner.try_forecast(torch.ones(1, 160), [160], 16)
    for _ in range(9):
        owner.try_forecast(torch.ones(1, 192), [192], 16)
    assert set(owner.captures) == {(1, 128, 16), (1, 160, 16), (1, 192, 16)} and owner.evictions == 1
    # The evicted startup shape needs the usual eager hits before it is captured again.
    assert owner.try_forecast(torch.ones(1, 64), [64], 16) is None


def test_dynamic_graph_startup_list_skips_without_failing_while_memory_is_short(monkeypatch):
    owner, built, torch = _dynamic_graph(monkeypatch, limit=2, free=1024**3, warm_shapes=((1, 64, 16),))
    owner._capture_startup_shapes()
    snapshot = owner.snapshot()
    assert not built and (snapshot['startup_captures'], snapshot['low_memory_skips'], snapshot['failed_captures']) == (0, 1, 0)


def test_dynamic_graph_startup_list_cannot_exceed_the_limit_or_other_modes(monkeypatch):
    owner, built, torch = _dynamic_graph(monkeypatch, limit=2)
    with pytest.raises(ValueError, match='exceed the graph limit 1'):
        type(owner)(mode='dynamic', limit=1, warm_shapes=((1, 64, 16), (1, 128, 16)))
    with pytest.raises(ValueError, match='require the dynamic graph mode'):
        type(owner)(mode='fixed', warm_shapes=((1, 64, 16),))


def test_dynamic_graph_startup_failure_releases_everything(monkeypatch):
    owner, built, torch = _dynamic_graph(monkeypatch, limit=3, warm_shapes=((1, 64, 16), (1, 128, 16)))
    original = owner.capture_type

    def capture(runtime, device, shape, warmups, stream=None):
        if shape[1] == 128:
            raise RuntimeError('broken capture')
        return original(runtime, device, shape, warmups, stream)

    owner.capture_type = capture
    with pytest.raises(RuntimeError, match='broken capture'):
        owner._capture_startup_shapes()
    assert not owner.captures and owner.runtime is None
