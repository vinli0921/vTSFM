"""Regression for replaying changing values and masks without aliasing old results."""

from dataclasses import asdict
import os
from types import SimpleNamespace

import pytest

import test_routing_engine


gpu = test_routing_engine.gpu


@pytest.fixture
def toto_model_class(monkeypatch):
    import importlib
    import sys
    from types import ModuleType

    from vtsfm.adapters.toto2.admission import DEFAULT_LIMITS

    init_calls = []

    class BaseForecastModel:
        def __init__(self, *, vllm_config, prefix=''):
            init_calls.append((vllm_config, prefix))
            self.forecast_limits = DEFAULT_LIMITS
            self.runtime = SimpleNamespace(fixed_forecast=None)

    vllm = ModuleType('vllm')
    vllm.__path__ = []
    vllm_multimodal = ModuleType('vllm.multimodal')
    vllm_multimodal.MULTIMODAL_REGISTRY = SimpleNamespace(
        register_processor=lambda *args, **kwargs: (lambda cls: cls))
    multimodal = ModuleType('vtsfm.adapters.multimodal')
    multimodal.ForecastInputBuilder = object
    multimodal.ForecastMultiModalProcessor = object
    multimodal.ForecastProcessingInfo = object
    pooling = ModuleType('vtsfm.adapters.pooling')
    pooling.ForecastModel = BaseForecastModel
    runtime = ModuleType('vtsfm.adapters.toto2.runtime')
    runtime.TotoRuntime = object
    graph_serving = ModuleType('vtsfm.adapters.toto2.graph_serving')
    graph_serving.TotoForecastGraph = lambda shape, *args: SimpleNamespace(shape=shape)

    adapters_pkg = importlib.import_module('vtsfm.adapters')
    toto_pkg = importlib.import_module('vtsfm.adapters.toto2')
    stubs = {
        'vllm': vllm,
        'vllm.multimodal': vllm_multimodal,
        'vtsfm.adapters.multimodal': multimodal,
        'vtsfm.adapters.pooling': pooling,
        'vtsfm.adapters.toto2.runtime': runtime,
        'vtsfm.adapters.toto2.graph_serving': graph_serving,
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    for pkg, attr in ((adapters_pkg, 'multimodal'), (adapters_pkg, 'pooling'),
                      (toto_pkg, 'runtime'), (toto_pkg, 'graph_serving')):
        monkeypatch.setattr(pkg, attr, stubs[f'{pkg.__name__}.{attr}'], raising=False)

    model_name = 'vtsfm.adapters.toto2.model'
    monkeypatch.setitem(sys.modules, model_name, None)
    sys.modules.pop(model_name)
    monkeypatch.setattr(toto_pkg, 'model', None, raising=False)
    module = importlib.import_module(model_name)
    return module.VTSFMTotoForForecasting, init_calls


def _toto_graph_vllm_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True, enable_sleep_mode=False, runner_type='pooling'),
        scheduler_config=SimpleNamespace(async_scheduling=False, max_num_seqs=4),
        use_v2_model_runner=False,
        parallel_config=SimpleNamespace(data_parallel_size=1, tensor_parallel_size=1, pipeline_parallel_size=1,
                                        worker_cls='vtsfm.worker.ForecastWorker'),
        speculative_config=None,
        lora_config=None,
        weight_transfer_config=None,
    )


def _set_valid_graph_env(monkeypatch):
    from vtsfm.adapters.toto2.graph_config import GRAPH_SHAPE_ENV
    from vtsfm.compilation import EXECUTION_ENV
    from vtsfm.precision import PRECISION_ENV, TF32_OVERRIDE_ENV

    monkeypatch.setenv(GRAPH_SHAPE_ENV, '5,512,96')
    monkeypatch.setenv(PRECISION_ENV, 'fp32')
    monkeypatch.setenv(TF32_OVERRIDE_ENV, '0')
    monkeypatch.setenv(EXECUTION_ENV, 'eager')


def test_toto_worker_checks_fused_graph_settings_before_loading_model(monkeypatch, toto_model_class):
    from vtsfm.adapters.toto2.graph_config import GRAPH_SHAPE_ENV
    from vtsfm.config import FORECAST_BATCH_ROWS_ENV

    model_cls, init_calls = toto_model_class
    _set_valid_graph_env(monkeypatch)
    monkeypatch.setenv(GRAPH_SHAPE_ENV, 'fused')
    config = _toto_graph_vllm_config()
    monkeypatch.setenv(FORECAST_BATCH_ROWS_ENV, '2')
    with pytest.raises(ValueError, match='fused'):
        model_cls(vllm_config=config)
    monkeypatch.setenv(FORECAST_BATCH_ROWS_ENV, '16')
    config.scheduler_config.max_num_seqs = 1
    with pytest.raises(ValueError, match='fused'):
        model_cls(vllm_config=config)
    config.scheduler_config.max_num_seqs = 4
    config.parallel_config.worker_cls = 'auto'
    with pytest.raises(ValueError, match='fused'):
        model_cls(vllm_config=config)
    assert not init_calls
    model = model_cls(vllm_config=_toto_graph_vllm_config())
    assert model.runtime.fixed_forecast.shape == 'fused'


@pytest.mark.parametrize('override, match', [
    ('0', 'stride-aware scaling'),
    ('1', 'stride-aware scaling'),
    ('native-layout', 'stride-aware scaling'),
    ('bad', 'VTSFM_TOTO_FAST_UNIT_SCALING'),
])
def test_toto_model_init_rejects_incompatible_or_invalid_graph_scaling(
        toto_model_class, monkeypatch, override, match):
    from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV

    model_cls, init_calls = toto_model_class
    _set_valid_graph_env(monkeypatch)
    monkeypatch.setenv(UNIT_SCALING_ENV, override)
    with pytest.raises(ValueError, match=match):
        model_cls(vllm_config=_toto_graph_vllm_config())
    assert init_calls == []


@pytest.mark.parametrize('override', [None, 'stride-aware'])
def test_toto_model_init_accepts_unset_or_stride_aware_graph_scaling(
        toto_model_class, monkeypatch, override):
    from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV

    model_cls, init_calls = toto_model_class
    _set_valid_graph_env(monkeypatch)
    if override is None:
        monkeypatch.delenv(UNIT_SCALING_ENV, raising=False)
    else:
        monkeypatch.setenv(UNIT_SCALING_ENV, override)
    model = model_cls(vllm_config=_toto_graph_vllm_config())
    assert len(init_calls) == 1
    assert model.runtime.fixed_forecast.shape == (5, 512, 96)


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get('VTSFM_RUN_TOTO_GRAPH_HTTP') != '1',
                    reason='Run on an idle A100 with VTSFM_RUN_TOTO_GRAPH_HTTP=1')
@pytest.mark.parametrize('mode, rows, width, horizon, captures', [
    ('2,64,800', 2, 64, 800, 1),
    ('fused', 1, 2048, 96, 4),
])
def test_toto_graph_survives_multiblock_eager_fallback_and_fused_requests(
        gpu, tmp_path, monkeypatch, mode, rows, width, horizon, captures):
    from model_integration_support import compare_response
    from model_serving_support import save_json
    from test_model_admission import _bounded_calls, _case, _empty, _measure, _native, _post, _rpc, _server, _wave
    from vtsfm.adapters.toto2.admission import DEFAULT_LIMITS, forecast_cost
    from vtsfm.adapters.toto2.graph_config import GRAPH_SHAPE_ENV

    monkeypatch.setenv(GRAPH_SHAPE_ENV, mode)
    matched = _case('matched', (width,) * rows, -1., horizon=horizon)
    max_shape = (16, 8192, 1024)
    maximum = _case('maximum', (max_shape[1],) * max_shape[0], 0.25, horizon=max_shape[2], quantiles=(.5,))
    parts = {name: _case(name, (width,), offset, horizon=horizon) for name, offset in (('a', -2.), ('b', 3.))}
    cases = {'matched': matched, 'maximum': maximum, **parts}
    references = _native(tmp_path / 'native', gpu, 'toto2', cases)
    record = {'graph_shape': [rows, width, horizon], 'fallback_shape': max_shape, 'parity': []}

    def compare(label, predictions):
        parity = compare_response({'data': {'predictions': predictions}},
                                  {'name': label, 'data': cases[label]}, references[label],
                                  atol=1e-4, rtol=1e-4)
        record['parity'].append(parity)

    with _server(tmp_path / 'graph', gpu, 'toto2') as server:
        url, model, control = server['url'], server['model'], server['control']
        compare('matched', _post(url, model, 'match-before-fallback', matched))
        maximum_predictions, record['fallback_memory'] = _measure(server, gpu,
            lambda: _post(url, model, 'max-eager-fallback', maximum))
        compare('maximum', maximum_predictions)
        compare('matched', _post(url, model, 'match-after-fallback', matched))
        completed = _wave(server, 'graph-fused', ('a', 'b'), parts)
        _, calls = _bounded_calls(server, completed, asdict(DEFAULT_LIMITS), forecast_cost)
        assert [(call['kind'], call['rows']) for call in calls] == [('batch', 2)]
        for _, label, predictions in completed:
            compare(label, predictions)
        record['state'] = _empty(server)
        record['route'] = _rpc(control, url, 'bench_toto_forecast')
        assert record['route']['capture_attempts'] == captures
        assert record['route']['graph_replays'] == 3
        assert record['route']['fallbacks'] == 1
    save_json(tmp_path / 'toto-graph-evidence.json', record)


@pytest.mark.gpu
def test_toto_graph_stages_both_inputs_and_stays_stable_across_streams():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('Requires CUDA')
    from vtsfm.adapters.toto2.graph_serving import TotoForecastGraph

    # Use a small operator graph to isolate stream, mask and output ownership.
    # The model parity check is the separate real-model HTTP benchmark.
    runtime = SimpleNamespace(model=torch.nn.Linear(1, 1, device='cuda', dtype=torch.float32),
                              _forecast=lambda values, observed, horizon:
                                  values.masked_fill(~observed, 0)[:, None, :horizon])
    owner = TotoForecastGraph((2, 4, 3))
    owner.warm(runtime)
    try:
        # TotoRuntime.forecast and execute both run under inference mode.
        with torch.inference_mode():
            first = torch.arange(8, device='cuda', dtype=torch.float32).reshape(2, 4)
            mask = torch.ones_like(first, dtype=torch.bool)
            a = owner.try_forecast(first, mask, 3)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                second = (torch.arange(8, device='cuda', dtype=torch.float32) + 10).reshape(4, 2).T
                mask_b = second.T.remainder(3).bool().T
                assert not second.is_contiguous() and not mask_b.is_contiguous()
                b = owner.try_forecast(second, mask_b, 3)
                expected_b = runtime._forecast(second, mask_b, 3)
            torch.cuda.current_stream().wait_stream(stream)
            assert owner.try_forecast(first, mask, 2) is None
            a_again = owner.try_forecast(first, mask, 3)
            torch.testing.assert_close(a, first[:, None, :3], atol=0, rtol=0)
            torch.testing.assert_close(b, expected_b, atol=0, rtol=0)
            torch.testing.assert_close(a_again, a, atol=0, rtol=0)
            assert a.data_ptr() != a_again.data_ptr()
            assert owner.snapshot()['capture_attempts'] == 1
            assert owner.snapshot()['graph_replays'] == 3
            assert owner.snapshot()['fallbacks'] == 1
    finally:
        owner.close()


def test_dynamic_graphs_capture_repeated_shapes_and_evict_least_recent(monkeypatch):
    torch = pytest.importorskip('torch')
    from vtsfm.adapters.toto2 import graph_serving
    from vtsfm.adapters.toto2.graph_config import parse_graph_shape, validate_graph_shape
    from vtsfm.adapters.toto2.admission import DEFAULT_LIMITS

    assert parse_graph_shape('dynamic') == 'dynamic'
    validate_graph_shape('dynamic', DEFAULT_LIMITS)
    closed, seen = [], []

    class Capture:
        def __init__(self, runtime, device, shape, warmups=3, stream=None):
            assert warmups == 1 and stream in created
            if shape[0] == 9:
                raise torch.OutOfMemoryError('capture')
            self.shape, self.stream = shape, stream
            # Destroying a graph clears the cuBLAS workspace of its capture stream, so live captures never share one.
            assert all(capture.stream is not stream for capture in owner.captures.values())

        def replay(self, context, observed):
            seen.append((tuple(context.shape), bool(observed[:, 0].any())))
            return torch.full((self.shape[0], 9, self.shape[2]), float(self.shape[1]))

        def close(self):
            closed.append(self.shape)

    monkeypatch.setattr(graph_serving, '_Capture', Capture)
    free = [8 * 1024**3]
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free[0], free[0]))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    # Stand-in private streams: record which were created.
    created = []
    monkeypatch.setattr(graph_serving, 'new_private_stream', lambda device: created.append(object()) or created[-1])
    parameter = SimpleNamespace(device=SimpleNamespace(type='cuda'), dtype=torch.float32)
    runtime = SimpleNamespace(model=SimpleNamespace(
        parameters=lambda: iter([parameter]), config=SimpleNamespace(patch_size=32)))
    import itertools
    ticks = itertools.count()
    # One second passes between clock reads, so every call finds the worker idle.
    owner = graph_serving.TotoForecastGraph('dynamic', limit=2, clock=lambda: float(next(ticks)))
    with pytest.raises(RuntimeError, match='not initialized'):
        owner.try_forecast(torch.zeros(1, 64), torch.ones(1, 64, dtype=torch.bool), 96)
    owner.warm(runtime)

    def call(rows, width, horizon=96):
        return owner.try_forecast(torch.zeros(rows, width), torch.ones(rows, width, dtype=torch.bool), horizon)

    # Two eager calls, then the shape is captured. Widths 40 and 64 pad to one graph.
    assert call(2, 64) is None and call(2, 40) is None
    assert call(2, 40).shape == (2, 9, 96)
    assert seen == [((2, 64), False)]  # Left padding arrives unobserved.
    assert call(2, 64) is not None
    for _ in range(3):
        call(1, 64)
        call(3, 64)
    # The limit of two graphs evicted the least recently used shape.
    assert closed == [(2, 64, 96)] and set(owner.captures) == {(1, 64, 96), (3, 64, 96)}
    # A capture that runs out of memory keeps that shape eager. Its attempt
    # had already made room by evicting one graph.
    assert [call(9, 64) for _ in range(4)] == [None] * 4
    snapshot = owner.snapshot()
    assert snapshot['dynamic'] and snapshot['resident_graphs'] == 1 and snapshot['evictions'] == 2
    assert snapshot['failed_captures'] == 1 and snapshot['capture_attempts'] == 4
    assert snapshot['graph_replays'] == 4 and snapshot['replays_by_shape']['2x64x96'] == 2
    # An evicted shape runs eagerly again before it is recaptured.
    assert call(2, 64) is None and owner.snapshot()['capture_attempts'] == 4
    # Closed captures returned their streams: at most limit + 1 were created, and an evicted one was reused.
    assert len(created) == 2 and owner.snapshot()['private_streams'] == 2
    owner.close()
    assert len(closed) == 3 and sorted(map(id, owner.free_streams)) == sorted(map(id, created))


def test_dynamic_graph_shapes_round_up_within_the_work_limit(monkeypatch):
    torch = pytest.importorskip('torch')
    from dataclasses import replace
    from vtsfm.adapters.toto2 import graph_serving
    from vtsfm.adapters.toto2.admission import DEFAULT_LIMITS, forecast_cost
    from vtsfm.adapters.toto2.graph_config import dynamic_graph_shape

    # Without fusion only the row count rounds; the width pads to a whole patch.
    assert dynamic_graph_shape(3, 500, 100, DEFAULT_LIMITS) == (4, 512, 100)
    fused = dict(fuse_contexts=True, fuse_horizons=True)
    assert dynamic_graph_shape(3, 700, 100, DEFAULT_LIMITS, **fused) == (4, 1024, 128)
    assert dynamic_graph_shape(1, 2048, 720, DEFAULT_LIMITS, **fused) == (1, 2048, 768)
    assert dynamic_graph_shape(16, 8192, 900, DEFAULT_LIMITS, **fused)[1:] == (8192, 900)  # Multi-block stays exact.
    # A rounded shape that exceeds the model-call work limit keeps more of its own dimensions.
    tight = replace(DEFAULT_LIMITS, max_execution_work=3 * forecast_cost(1, 1024, 128).work_units)
    assert dynamic_graph_shape(3, 700, 100, tight, **fused) == (4, 704, 128)
    # Past the free token budget a shape grows by at most a quarter, so rows and width stay.
    assert dynamic_graph_shape(6, 3000, 336, DEFAULT_LIMITS, **fused) == (6, 3008, 512)
    from vtsfm.adapters.toto2.graph_config import DYNAMIC_GRAPH_LIMIT_ENV, dynamic_graph_limit
    assert dynamic_graph_limit({}) == 32 and dynamic_graph_limit({DYNAMIC_GRAPH_LIMIT_ENV: '8'}) == 8
    with pytest.raises(ValueError, match='1 to 64'):
        dynamic_graph_limit({DYNAMIC_GRAPH_LIMIT_ENV: '0'})

    class Capture:
        def __init__(self, runtime, device, shape, warmups=3, stream=None):
            self.shape, self.stream = shape, stream

        def replay(self, context, observed):
            assert tuple(context.shape) == self.shape[:2]
            # Padded rows repeat the last series; left padding is unobserved.
            assert torch.equal(context[-1], context[2]) and not observed[:, 0].any()
            return torch.arange(self.shape[0] * 9 * self.shape[2], dtype=torch.float32).reshape(self.shape[0], 9, -1)

        def close(self):
            pass

    import functools
    parameter = SimpleNamespace(device=SimpleNamespace(type='cuda'), dtype=torch.float32)
    runtime = SimpleNamespace(model=SimpleNamespace(
        parameters=lambda: iter([parameter]), config=SimpleNamespace(patch_size=32)))
    import itertools
    ticks = itertools.count()
    owner = graph_serving.TotoForecastGraph(
        'dynamic', functools.partial(dynamic_graph_shape, limits=DEFAULT_LIMITS, **fused),
        clock=lambda: float(next(ticks)))
    monkeypatch.setattr(graph_serving, 'new_private_stream', lambda device: object())
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (8 * 1024**3, 8 * 1024**3))
    original = graph_serving._Capture
    graph_serving._Capture = Capture
    try:
        owner.warm(runtime)
        context = torch.arange(3 * 700, dtype=torch.float32).reshape(3, 700)
        outputs = [owner.try_forecast(context, torch.ones(3, 700, dtype=torch.bool), 100) for _ in range(3)]
    finally:
        graph_serving._Capture = original
    assert outputs[:2] == [None, None]
    expected = torch.arange(4 * 9 * 128, dtype=torch.float32).reshape(4, 9, 128)[:3, :, :100]
    assert torch.equal(outputs[2], expected)
    assert outputs[2].untyped_storage().nbytes() == outputs[2].numel() * 4  # Compact, not a view.
    assert owner.snapshot()['replays_by_shape'] == {'4x1024x128': 1}


def test_dynamic_graphs_defer_captures_while_requests_are_waiting(monkeypatch):
    torch = pytest.importorskip('torch')
    from vtsfm.adapters.toto2 import graph_serving

    class Capture:
        def __init__(self, runtime, device, shape, warmups=3, stream=None):
            self.shape, self.stream = shape, stream

        def replay(self, context, observed):
            return torch.zeros(self.shape[0], 9, self.shape[2])

        def close(self):
            pass

    monkeypatch.setattr(graph_serving, '_Capture', Capture)
    free = [8 * 1024**3]
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free[0], free[0]))
    monkeypatch.setattr(graph_serving, 'new_private_stream', lambda device: object())
    now = [100.0]
    parameter = SimpleNamespace(device=SimpleNamespace(type='cuda'), dtype=torch.float32)
    runtime = SimpleNamespace(model=SimpleNamespace(
        parameters=lambda: iter([parameter]), config=SimpleNamespace(patch_size=32)))
    owner = graph_serving.TotoForecastGraph('dynamic', clock=lambda: now[0])
    owner.warm(runtime)

    def call(rows):
        output = owner.try_forecast(torch.zeros(rows, 64), torch.ones(rows, 64, dtype=torch.bool), 96)
        if output is None:
            owner.finished()  # The runtime reports the end of the eager call.
        return output

    # Back-to-back calls mean requests are waiting: the shape stays eager until its ninth call.
    assert [call(2) is None for _ in range(9)] == [True] * 8 + [False]
    assert owner.snapshot()['deferred_captures'] == 6
    # After an idle gap the third call of a new shape captures.
    assert call(3) is None and call(3) is None
    now[0] += 0.05
    assert call(3) is not None
    assert owner.snapshot()['capture_attempts'] == 2
    # With less than 2 GiB free, a shape due for capture keeps the resident graphs and is retried later.
    free[0] = 1024**3
    for _ in range(3):
        now[0] += 0.05
        assert call(4) is None
    snapshot = owner.snapshot()
    assert (snapshot['low_memory_skips'], snapshot['failed_captures'], snapshot['capture_attempts']) == (1, 0, 2)
    assert snapshot['resident_graphs'] == 2 and snapshot['evictions'] == 0
    # Once memory frees up, the shape captures after the usual eager calls.
    free[0] = 8 * 1024**3
    for expected in (None, None):
        now[0] += 0.05
        assert call(4) is expected
    now[0] += 0.05
    assert call(4) is not None and owner.snapshot()['capture_attempts'] == 3


def test_toto_warm_shapes_are_checked_against_the_dynamic_rounding():
    from dataclasses import replace
    from vtsfm.adapters.toto2.admission import DEFAULT_LIMITS
    from vtsfm.adapters.toto2.graph_config import dynamic_graph_warm_shapes

    env = {'VTSFM_TOTO_FORECAST_GRAPH_SHAPE': 'dynamic'}
    fused = dict(fuse_contexts=True, fuse_horizons=True)

    def parse(value, limits=DEFAULT_LIMITS, fusion=fused, **extra):
        return dynamic_graph_warm_shapes(limits, {**env, 'VTSFM_TOTO_FORECAST_GRAPH_WARM': value, **extra}, **fusion)

    assert dynamic_graph_warm_shapes(DEFAULT_LIMITS, env) == ()
    assert parse(' 1x512x128, 4x1024x128,6x3008x512 ') == ((1, 512, 128), (4, 1024, 128), (6, 3008, 512))
    # Without fusion the width and horizon stay; rows still round to a power of two.
    assert parse('4x544x100', fusion={}) == ((4, 544, 100),)
    for value, fusion, message in (('3x512x128', fused, 'never produced'), ('3x512x96', {}, 'never produced'),
                                   ('1x512x96', fused, 'never produced'), ('1x500x128', fused, 'multiple of 32'),
                                   ('17x512x128', fused, 'admission limits'), ('1x512', fused, 'ROWSxWIDTHxHORIZON'),
                                   ('1x512x128,1x512x128', fused, 'twice')):
        with pytest.raises(ValueError, match=message):
            parse(value, fusion=fusion)
    with pytest.raises(ValueError, match='more than the graph limit 1'):
        parse('1x512x128,2x512x128', VTSFM_TOTO_FORECAST_GRAPH_LIMIT='1')
    with pytest.raises(ValueError, match='requires VTSFM_TOTO_FORECAST_GRAPH_SHAPE=dynamic'):
        dynamic_graph_warm_shapes(DEFAULT_LIMITS, {'VTSFM_TOTO_FORECAST_GRAPH_WARM': '1x512x128'})
    # A power-of-two width wider than any admissible request is produced only by narrower calls.
    tight = replace(DEFAULT_LIMITS, max_context=992)
    assert parse('1x992x128', tight) == ((1, 992, 128),)
    with pytest.raises(ValueError, match='admission limits'):
        parse('1x1024x128', tight)


def test_toto_dynamic_graph_captures_the_startup_list(monkeypatch):
    torch = pytest.importorskip('torch')
    from vtsfm.adapters.toto2 import graph_serving

    built, closed = [], []

    class Capture:
        def __init__(self, runtime, device, shape, warmups=3, stream=None):
            if shape[0] == 9:
                raise torch.OutOfMemoryError('capture')
            if shape[0] == 7:
                raise RuntimeError('capture broke')
            self.shape, self.stream, self.warmups = shape, stream, warmups
            built.append(shape)

        def replay(self, context, observed):
            return torch.zeros(self.shape[0], 9, self.shape[2])

        def close(self):
            closed.append(self.shape)

    monkeypatch.setattr(graph_serving, '_Capture', Capture)
    monkeypatch.setattr(graph_serving, 'new_private_stream', lambda device: object())
    free = [8 * 1024**3]
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free[0], free[0]))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    parameter = SimpleNamespace(device=SimpleNamespace(type='cuda'), dtype=torch.float32)
    runtime = SimpleNamespace(model=SimpleNamespace(
        parameters=lambda: iter([parameter]), config=SimpleNamespace(patch_size=32)))

    def owner(shapes, limit=4):
        return graph_serving.TotoForecastGraph('dynamic', limit=limit, clock=lambda: 100.0, warm_shapes=shapes)

    graph = owner(((1, 64, 96), (9, 64, 96), (2, 64, 96)))
    graph.warm(runtime)
    # The out-of-memory shape stays eager; the others are captured with three warmups, and the last listed is evicted first.
    assert list(graph.captures) == [(2, 64, 96), (1, 64, 96)] and (9, 64, 96) in graph.failed
    assert all(capture.warmups == 3 for capture in graph.captures.values())
    assert graph.try_forecast(torch.zeros(2, 64), torch.ones(2, 64, dtype=torch.bool), 96) is not None
    snapshot = graph.snapshot()
    assert (snapshot['startup_captures'], snapshot['capture_attempts'], snapshot['graph_replays']) == (2, 3, 1)
    assert snapshot['replays_by_shape'] == {'1x64x96': 0, '2x64x96': 1}

    free[0] = 1024**3
    low = owner(((1, 64, 96),))
    low.warm(runtime)
    assert not low.captures and low.snapshot()['low_memory_skips'] == 1 and not low.failed
    free[0] = 8 * 1024**3

    broken = owner(((1, 64, 96), (7, 64, 96)))
    with pytest.raises(RuntimeError, match='capture broke'):
        broken.warm(runtime)
    assert not broken.captures and broken.runtime is None and (1, 64, 96) in closed
    with pytest.raises(ValueError, match='exceed the graph limit 1'):
        owner(((1, 64, 96), (2, 64, 96)), limit=1)
    with pytest.raises(ValueError, match='requires the dynamic graph mode'):
        graph_serving.TotoForecastGraph('fused', warm_shapes=((1, 64, 96),))
