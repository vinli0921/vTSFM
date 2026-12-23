"""CPU checks for evidence written by the cross-engine benchmark runner."""

import base64
from contextlib import nullcontext
import json
import struct
import sys
from types import SimpleNamespace

import pytest

from benchmarks.engines import run


@pytest.mark.parametrize('layout', [None, 'packed', 'split'])
def test_prevent_replaying_a_timesfm_export_with_another_projection_layout(monkeypatch, tmp_path, layout):
    from benchmarks.engines.exports import ExportedForecaster, MANIFEST_FILE
    from vtsfm.adapters import get_adapter

    spec = get_adapter('timesfm25')
    manifest = dict(format='torchscript-trace', adapter='timesfm25', precision='fp32',
                    model_id=spec.model_id, model_revision=spec.model_revision,
                    geometry=[1, 2048, 96], torch='2', cuda='13', device='cuda:0',
                    atol=1e-4, rtol=1e-4)
    if layout is not None:
        manifest['timesfm_flip_layout'] = layout
    (tmp_path / MANIFEST_FILE).write_text(json.dumps(manifest))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(__version__='2', version=SimpleNamespace(cuda='13')))
    with pytest.raises(ValueError, match='timesfm_flip_layout'):
        ExportedForecaster('timesfm25', tmp_path)


def test_trace_reload_rejects_a_parameter_on_another_gpu(monkeypatch):
    from benchmarks.engines.exports import _load_trace

    parameters = [('encoder.weight', SimpleNamespace(device='cuda:0')),
                  ('head.bias', SimpleNamespace(device='cuda:1'))]
    model = SimpleNamespace(named_parameters=lambda: iter(parameters))
    trace = SimpleNamespace(eval=lambda: model)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(jit=SimpleNamespace(load=lambda path: trace)))

    with pytest.raises(ValueError, match=r'head\.bias.*cuda:1.*cuda:0'):
        _load_trace('model.pt', 'cuda:0')


def test_compact_trace_keeps_the_logical_cases_and_item_ids():
    case = {'name': 'case', 'data': {
        'inputs': [{'item_id': 'original', 'target': [1.25, -0.5]}],
        'parameters': {'prediction_length': 4, 'quantile_levels': [0.5]},
    }}
    point = {'load': 'poisson', 'case_group': 'W3', 'names': ['case'], 'rate': 80}
    dense, dense_cases = run.trace(point, {'case': case}, 'model', 2, 1, 0)
    compact, compact_cases = run.trace(point, {'case': case}, 'model', 2, 1, 0,
                                       payload_form='base64')
    for fields in ('case', 'item_ids', 'offset_s'):
        assert [entry[fields] for entry in compact] == [entry[fields] for entry in dense]
    assert dense_cases == compact_cases
    assert compact[0]['payload_sha256'] != dense[0]['payload_sha256']
    compact_data = json.loads(compact[0]['encoded'])['data']
    from vtsfm.adapters.forecast import parse_request
    from vtsfm.adapters.moirai2.spec import FORECAST_SETTINGS

    assert 'inputs' not in compact_data
    inputs, horizon, levels = parse_request(compact_data, FORECAST_SETTINGS)
    assert inputs[0]['item_id'] == compact[0]['item_ids'][0]
    assert list(inputs[0]['target']) == [1.25, -0.5]
    assert horizon == 4 and list(levels) == [0.5]


def test_compact_trace_encodes_multi_series_row_major():
    case = {'name': 'batch2', 'data': {
        'inputs': [
            {'item_id': 'series-a', 'target': [1.25, -0.5, 3.0]},
            {'item_id': 'series-b', 'target': [-2.0, 0.25, 4.5]},
        ],
        'parameters': {'prediction_length': 4, 'quantile_levels': [0.1, 0.5, 0.9]},
    }}
    point = {'load': 'sequential', 'case_group': 'W2', 'names': ['batch2'], 'rate': None}
    compact, _ = run.trace(point, {'batch2': case}, 'model', 1, 1, 0, payload_form='base64')
    compact_data = json.loads(compact[0]['encoded'])['data']
    assert 'inputs' not in compact_data
    assert compact_data['inputs_b64']['shape'] == [2, 3]
    raw = base64.b64decode(compact_data['inputs_b64']['data'])
    assert struct.unpack('<6f', raw) == (1.25, -0.5, 3.0, -2.0, 0.25, 4.5)

    from vtsfm.adapters.forecast import parse_request
    from vtsfm.adapters.moirai2.spec import FORECAST_SETTINGS

    inputs, horizon, levels = parse_request(compact_data, FORECAST_SETTINGS)
    assert [item['item_id'] for item in inputs] == compact[0]['item_ids']
    assert [list(item['target']) for item in inputs] == [[1.25, -0.5, 3.0], [-2.0, 0.25, 4.5]]
    assert horizon == 4 and list(levels) == [0.1, 0.5, 0.9]


def test_compact_payload_rejects_ragged_series():
    ragged = {'name': 'ragged', 'data': {
        'inputs': [
            {'item_id': 'series-a', 'target': [1.0, 2.0]},
            {'item_id': 'series-b', 'target': [3.0, 4.0, 5.0]},
        ],
        'parameters': {'prediction_length': 4, 'quantile_levels': [0.5]},
    }}
    point = {'load': 'sequential', 'case_group': 'W2', 'names': ['ragged'], 'rate': None}
    with pytest.raises(ValueError, match='Compact base64 payload requires equal-length finite series with item_ids'):
        run._forecast_body('model', ragged, 'base64')
    with pytest.raises(ValueError, match='Compact base64 payload requires equal-length finite series with item_ids'):
        run.trace(point, {'ragged': ragged}, 'model', 1, 1, 0, payload_form='base64')
    assert 'inputs' in json.loads(run._forecast_body('model', ragged, 'json'))['data']


@pytest.mark.parametrize('adapter,engines,form,error', [
    ('timesfm25', ('vtsfm-moirai-univariate',), 'json', 'requires --adapter moirai2'),
    ('moirai2', None, 'base64', 'base64 payloads require FastAPI or vTSFM'),
    ('moirai2', ('ray',), 'base64', 'base64 payloads require FastAPI or vTSFM'),
    ('moirai2', ('triton',), 'base64', 'base64 payloads require FastAPI or vTSFM'),
    ('moirai2', ('triton-compiled',), 'base64', 'base64 payloads require FastAPI or vTSFM'),
])
def test_experimental_arms_refuse_incompatible_configuration(monkeypatch, capsys, adapter, engines, form, error):
    argv = ['run', '--adapter', adapter, '--payload-form', form, '--cases', 'unused', '--output', 'unused']
    if engines is not None:
        argv.extend(['--engines', *engines])
    monkeypatch.setattr('sys.argv', argv)
    with pytest.raises(SystemExit, match='2'):
        run.main()
    assert error in capsys.readouterr().err


@pytest.mark.parametrize('adapter,engines,error', [
    ('moirai2', ('vtsfm-whole', 'fastapi'), 'Only vTSFM engines support --precision tf32'),
    ('moirai2', ('vtsfm-whole-wide',), 'vtsfm-whole-wide requires --precision fp32'),
])
def test_tf32_refuses_unmeasured_configurations(monkeypatch, capsys, adapter, engines, error):
    monkeypatch.setattr('sys.argv', ['run', '--adapter', adapter, '--precision', 'tf32', '--cases', 'unused',
                                     '--output', 'unused', '--engines', *engines])
    with pytest.raises(SystemExit, match='2'):
        run.main()
    assert error in capsys.readouterr().err


def _launch(tmp_path, monkeypatch, adapter, engine, precision='fp32', fuse_horizons=False, fuse_contexts=False,
            trace_calls=False, baseline_fast_scaling=False, toto_unit_scaling=None):
    """Run ``run_http`` against a fake server; return the command, environment and settings."""
    from benchmarks import run as benchmarks_run

    captured = {}

    class FakeOwner:
        def __init__(self, directory, ray_runtime):
            self.directory = directory

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def spawn(self, command, env, name):
            captured['command'] = list(command)
            captured['env'] = dict(env)
            return SimpleNamespace(pid=4321)

    listener = SimpleNamespace(bind=lambda address: None, getsockname=lambda: ('127.0.0.1', 18579))
    monkeypatch.setattr(run, 'socket', SimpleNamespace(socket=lambda: nullcontext(listener)))
    monkeypatch.setattr(run, 'EngineProcesses', FakeOwner)
    monkeypatch.setattr(run, 'ServingMonitor', lambda mon, child: SimpleNamespace(
        verify=lambda: None, used=lambda: 1024, checks=1, conflicts=[],
    ))
    monkeypatch.setattr(run, 'wait_ready', lambda *args, **kwargs: None)
    monkeypatch.setattr(run, 'ensure_port_free', lambda *args, **kwargs: None)
    monkeypatch.setattr(benchmarks_run, 'memory', lambda *args, **kwargs: {
        'cuda_matmul_allow_tf32': precision == 'tf32', 'gpu': {'uuid': 'GPU-test'},
    })
    monkeypatch.setattr(benchmarks_run, 'ensure_worker_gpu', lambda *args, **kwargs: None)

    args = SimpleNamespace(
        adapter=adapter, gpu=0, precision=precision, payload_form='json', diagnostic=False, nsys=None,
        fuse_horizons=fuse_horizons, fuse_contexts=fuse_contexts, trace_calls=trace_calls,
        baseline_fast_scaling=baseline_fast_scaling, toto_unit_scaling=toto_unit_scaling, startup_timeout=5, timeout=5, rates=(), requests=1, seed=0,
    )
    monitor = SimpleNamespace(uuid='GPU-test', assert_idle=lambda: None, wait_idle=lambda: None)
    directory = tmp_path / f'round-1-{engine}'
    record = run.run_http(args, engine, directory, monitor, cases={}, workloads={}, model='model',
                          reference={}, number=1)

    assert record['status'] == 'passed', record.get('error')
    return captured['command'], captured['env'], json.loads((directory / 'server.json').read_text())['settings']


@pytest.mark.parametrize('adapter,engine,setting,variable,expected', [
    ('moirai2', 'vtsfm-whole', 'attention', 'VTSFM_MOIRAI_ATTENTION', 'upstream'),
    ('moirai2', 'vtsfm-moirai-univariate', 'attention', 'VTSFM_MOIRAI_ATTENTION', 'univariate'),
    ('timesfm25', 'vtsfm-whole', 'timesfm_flip_layout', 'VTSFM_TIMESFM_FLIP_LAYOUT', 'split-linear'),
    ('timesfm25', 'vtsfm-continuous', 'timesfm_flip_layout', 'VTSFM_TIMESFM_FLIP_LAYOUT', 'split-linear'),
])
def test_run_http_records_the_launched_model_policy(
    tmp_path, monkeypatch, adapter, engine, setting, variable, expected,
):
    # Ambient Moirai attention must not leak into the opposite arm.
    ambient = 'univariate' if expected == 'upstream' else 'upstream'
    monkeypatch.setenv('VTSFM_MOIRAI_ATTENTION', ambient)
    monkeypatch.delenv('VTSFM_TIMESFM_FLIP_LAYOUT', raising=False)
    _, env, settings = _launch(tmp_path, monkeypatch, adapter, engine)
    assert env[variable] == expected
    assert settings[setting] == expected
    assert settings['launch_environment'][variable] == expected


@pytest.mark.parametrize('horizons', [False, True])
@pytest.mark.parametrize('contexts', [False, True])
def test_run_http_passes_fusion_options_to_the_server(tmp_path, monkeypatch, horizons, contexts):
    expected = {'VTSFM_FUSE_HORIZONS': str(int(horizons)), 'VTSFM_FUSE_CONTEXTS': str(int(contexts))}
    for name, value in expected.items():  # Inherited settings must not change any arm.
        monkeypatch.setenv(name, '0' if value == '1' else '1')
    _, env, settings = _launch(tmp_path, monkeypatch, 'toto2', 'vtsfm-whole',
                               fuse_horizons=horizons, fuse_contexts=contexts)
    for name, value in expected.items():
        assert env[name] == settings['launch_environment'][name] == value


@pytest.mark.parametrize('engine,precision,slots,rows', [
    ('vtsfm-whole', 'tf32', 4, 8), ('vtsfm-whole-wide', 'fp32', 16, 16),
])
def test_run_http_launches_the_requested_precision_and_slots(tmp_path, monkeypatch, engine, precision, slots, rows):
    monkeypatch.delenv('VTSFM_MOIRAI_ATTENTION', raising=False)
    command, env, settings = _launch(tmp_path, monkeypatch, 'moirai2', engine, precision=precision)
    assert command[command.index('--max-num-seqs') + 1] == str(slots)
    assert (env['VTSFM_PRECISION'], env['NVIDIA_TF32_OVERRIDE'], env['VTSFM_FORECAST_BATCH_ROWS']) == (
        precision, '1' if precision == 'tf32' else '0', str(rows))
    assert json.loads(env['VTSFM_FORECAST_LIMITS'])['max_scheduled_requests'] == slots
    assert (settings['precision'], settings['max_active_slots']) == (precision, slots)


@pytest.mark.parametrize("engine", ["native", "vtsfm-whole"])
def test_sequential_interrupt_keeps_finished_samples(tmp_path, monkeypatch, engine):
    calls = 0

    def forecast(*args, **kwargs):
        nonlocal calls
        calls += 1
        # Three warmups, two completed timed calls, and one interrupted call.
        if calls == 6:
            raise KeyboardInterrupt
        identity = kwargs.get("headers", {}).get("X-Request-Id")
        body = {"request_id": f"pooling-{identity}", "data": {"predictions": [{}]}}
        return SimpleNamespace(status_code=200, json=lambda: body)

    monkeypatch.setattr(run, "native_comparison", lambda *args: None)
    monkeypatch.setattr(run, "compare_response", lambda *args: None)
    native = SimpleNamespace(predict_array=forecast) if engine == "native" else None
    monitor = SimpleNamespace(verify=lambda: None, used=lambda: 2048, conflicts=[])
    args = SimpleNamespace(requests=8, seed=0, nsys=None, timeout=1, payload_form='json')
    case = {"name": "case", "data": {"inputs": [{"item_id": "series", "target": [0.0]}]}}
    point = dict(load="sequential", names=["case"], case_group="W1", workload="W1", rate=None)
    directory = tmp_path / "W1"

    with pytest.raises(KeyboardInterrupt):
        run.measure(directory, point, {"case": case}, "model", args, 1, monitor, lambda _: {},
                    engine=engine, native=native, control=SimpleNamespace(post=forecast),
                    url="http://localhost", reference={"case": None})

    result = json.loads((directory / "point.json").read_text())
    assert result["status"] == "failed"
    assert result["interrupted"] is True
    assert result["offered"] == 3
    assert result["completed"] == 2
    assert result["rejected"] == result["failed"] == 0
    assert result["elapsed_wall_s"] > 0
    assert [sample["index"] for sample in result["samples"]] == [0, 1]
    assert all(sample["latency_s"] >= 0 for sample in result["samples"])
    assert result["peak_resident_gpu_bytes"] == 2048
    assert result["nvml_samples"]


def test_mixed_w3_replaces_only_the_offered_load_cases(monkeypatch):
    import numpy as np

    from benchmarks import model_evaluation
    from benchmarks.engines import workloads

    histories = np.arange(7 * 5000, dtype=np.float32).reshape(7, 5000)
    monkeypatch.setattr(model_evaluation, '_assetops_data',
                        lambda path: (histories, None, [str(i) for i in range(5000)], {'dataset': 'test'}))
    cases, provenance = workloads.metropt_mixed_cases('unused')
    lengths = [[len(item['target']) for item in case['data']['inputs']] for case in cases]
    assert lengths == [[512], [512, 512], [1024] * 4, [2048], [384, 512]]
    assert len({case['name'] for case in cases}) == 5 and provenance == {'dataset': 'test'}


def test_trace_w3_sizes_requests_from_trace_rows_in_order(monkeypatch, tmp_path):
    import numpy as np

    from benchmarks import model_evaluation
    from benchmarks.engines import workloads

    histories = np.arange(7 * 5000, dtype=np.float32).reshape(7, 5000)
    monkeypatch.setattr(model_evaluation, '_assetops_data',
                        lambda path: (histories, None, [str(i) for i in range(5000)], {'dataset': 'test'}))
    trace = tmp_path / 'trace.csv'
    trace.write_text('TIMESTAMP,ContextTokens,GeneratedTokens\n'
                     't0,7,3\nt1,374,44\nt2,14050,1899\nt3,374,44\nt4,1020,129\n')
    cases, provenance, source = workloads.metropt_trace_cases('unused', trace, 4, offset=1)
    shapes = [(len(case['data']['inputs'][0]['target']), case['data']['parameters']['prediction_length'])
              for case in cases]
    assert shapes == [(374, 44), (4096, 1024), (374, 44), (1020, 129)]
    assert all(len(case['data']['inputs']) == 1 for case in cases) and len({case['name'] for case in cases}) == 4
    # Equal sizes still carry different windows, and every window is real data inside the prepared series.
    assert cases[0]['data']['inputs'][0]['target'] != cases[2]['data']['inputs'][0]['target']
    assert all(0 < case['provenance']['origin'] <= 5000 for case in cases)
    assert (source['first_row'], source['clamped_rows'], source['distinct_shapes']) == (1, 1, 3)
    assert (source['first_timestamp'], source['last_timestamp']) == ('t1', 't4') and provenance == {'dataset': 'test'}
    assert workloads.trace_shapes(trace, 1)[0] == [(64, 3)]
    with pytest.raises(ValueError, match='cannot take 5 from row 1'):
        workloads.trace_shapes(trace, 5, 1)
    trace.write_text('TIMESTAMP,ContextTokens\nt0,7\n')
    with pytest.raises(ValueError, match='Trace needs the columns'):
        workloads.trace_shapes(trace, 1)
    pinned = tmp_path / 'AzureLLMInferenceTrace_conv.csv'
    pinned.write_text('TIMESTAMP,ContextTokens,GeneratedTokens\nt0,7,3\n')
    with pytest.raises(ValueError, match='Unexpected AzureLLMInferenceTrace_conv.csv SHA256'):
        workloads.trace_shapes(pinned, 1)


W6_NAMES = ['metropt-b1-c128-h128', 'metropt-b2-c128-h513', 'metropt-b1-c512-h129', 'metropt-b2-c512-h1024']
W6_ORDER = [W6_NAMES[index] for index in (3, 0, 3, 1, 2, 1, 2, 0)]


def _w6_cases():
    return {name: {'name': name, 'data': {
        'inputs': [{'item_id': f'{name}/row-{row}', 'target': [1.0, 2.0]} for row in range(rows)],
        'parameters': {'prediction_length': 4, 'quantile_levels': [0.5]},
    }} for name, rows in zip(W6_NAMES, (1, 2, 1, 2))}


def test_w6_trace_offers_fixed_mixed_bursts_and_keeps_a_partial_burst():
    http, native = (next(run.configurations({'w6': W6_NAMES}, native=flag)) for flag in (False, True))
    assert (http['load'], native['load']) == ('mixed-burst', 'sequential')
    arrivals, _ = run.trace(http, _w6_cases(), 'model', 36, 1, 0)
    # Two full bursts of 16 and four requests in the last one.
    assert [arrival['offset_s'] for arrival in arrivals] == [0.] * 16 + [.25] * 16 + [.5] * 4
    assert [arrival['case'] for arrival in arrivals] == (W6_ORDER * 5)[:36]
    assert [arrival['series'] for arrival in arrivals[:4]] == [2, 1, 2, 2]
    item_ids = [item for arrival in arrivals for item in arrival['item_ids']]
    assert len(set(item_ids)) == len(item_ids)
    # The independent native arm runs the same cases without an offer schedule.
    direct, _ = run.trace(native, _w6_cases(), 'model', 36, 1, 0)
    assert [arrival['case'] for arrival in direct] == [arrival['case'] for arrival in arrivals]
    assert all(arrival['offset_s'] is None for arrival in direct)


@pytest.mark.parametrize('names', [W6_NAMES[:3], [*W6_NAMES[:3], W6_NAMES[0]]])
def test_w6_trace_rejects_a_malformed_case_list(names):
    point = next(run.configurations({'w6': names}))
    with pytest.raises(ValueError, match='four distinct'):
        run.trace(point, _w6_cases(), 'model', 16, 1, 0)


def test_w6_warms_every_size_before_timing(tmp_path, monkeypatch):
    seen = []

    def forecast(data):
        seen.append(data['inputs'][0]['item_id'].split('/')[0])

    monkeypatch.setattr(run, 'native_comparison', lambda *args: None)
    monitor = SimpleNamespace(verify=lambda: None, used=lambda: 2048, conflicts=[])
    args = SimpleNamespace(requests=8, seed=0, nsys=None, timeout=1, payload_form='json')
    point = next(run.configurations({'w6': W6_NAMES}, native=True))
    run.measure(tmp_path / 'W6', point, _w6_cases(), 'model', args, 1, monitor, lambda _: {},
                engine='native', native=SimpleNamespace(predict_array=forecast),
                reference=dict.fromkeys(W6_NAMES))
    # The first three requests cover only two sizes. One warmup per size comes first.
    assert sorted(seen[:4]) == sorted(W6_NAMES)
    assert seen[4:] == W6_ORDER
    result = json.loads((tmp_path / 'W6' / 'point.json').read_text())
    assert result['status'] == 'passed' and result['completed'] == 8
    assert [sample['case'] for sample in result['samples']] == W6_ORDER


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2', 'moirai2'])
def test_manifest_adds_w6_for_every_model_and_explains_a_missing_fixture(monkeypatch, adapter):
    import numpy as np

    from benchmarks import model_evaluation
    from benchmarks.engines import workloads
    from benchmarks.prepare_data import COLUMNS

    steps = 9000
    series = np.sin(np.arange(len(COLUMNS) * steps).reshape(len(COLUMNS), steps) / 50).astype(np.float32)
    monkeypatch.setattr(model_evaluation, '_assetops_data', lambda _: (
        series, np.ones(steps, dtype=bool), [str(step) for step in range(steps)], {'source': 'synthetic'}))

    def chiller(_, path, rows):
        def one(name, count):
            inputs = [{'item_id': f'{name}/{row}', 'target': [0.] * 2048} for row in range(count)]
            return {'name': name, 'source': 'chiller6', 'provenance': {}, 'data': {
                'inputs': inputs, 'parameters': {'prediction_length': 96, 'quantile_levels': [.1, .5, .9]}}}
        return [one(f'b1-{index}', 1) for index in range(4)], one('large', rows), {}

    monkeypatch.setattr(workloads, 'chiller_cases', chiller)
    manifest = workloads.build_manifest(adapter, None, 'fixture')
    assert manifest['workloads']['w6'] == W6_NAMES and 'w6' not in manifest['omitted_workloads']
    names = [case['name'] for case in manifest['cases']]
    # W4 and W6 share one B2/C512/H1024 case.
    assert len(set(names)) == len(names) and set(W6_NAMES) <= set(names)
    cases = {case['name']: case for case in manifest['cases']}
    assert [(cases[name]['geometry']['rows'], cases[name]['geometry']['context'], cases[name]['geometry']['horizon'])
            for name in W6_NAMES] == [(1, 128, 128), (2, 128, 513), (1, 512, 129), (2, 512, 1024)]
    if adapter != 'toto2':
        assert manifest['workloads']['w4'] == [W6_NAMES[3]]
    point = next(run.configurations({'w6': manifest['workloads']['w6']}))
    arrivals, _ = run.trace(point, cases, 'model', 16, 1, 0)
    assert [arrival['case'] for arrival in arrivals] == W6_ORDER * 2

    without = workloads.build_manifest(adapter, None)
    assert 'w6' not in without['workloads']
    assert without['omitted_workloads']['w6'] == 'Prepared MetroPT fixture not supplied'


def test_ray_shape_policy_groups_equal_shapes_that_are_not_adjacent():
    from benchmarks.engines.ray_forecast import ForecastBatchCore

    def groups(by_shape, cap, requests):
        core = ForecastBatchCore.__new__(ForecastBatchCore)
        core.row_cap, core.group_by_shape = cap, by_shape
        return list(core.groups(requests))

    def request(key, rows=1, ragged=False):
        return {'key': key, 'rows': rows, 'ragged': ragged}

    short, long = (128, 96), (512, 96)
    mixed = [request(long, 2), request(short), request(long, 2), request(short),
             request(short, ragged=True), request(long, 2), request(short)]
    # The default policy batches only neighbours, so interleaved shapes run one by one.
    assert groups(False, 16, mixed) == [[index] for index in range(7)]
    assert groups(True, 16, mixed) == [[0, 2, 5], [1, 3, 6], [4]]
    # The row budget opens a new group for the same shape.
    assert groups(True, 4, mixed) == [[0, 2], [1, 3, 6], [4], [5]]
    assert run.RAY_WIDE_ENGINE in run.RAY_ENGINES and 'ray' in run.RAY_ENGINES


def test_counterbalanced_engine_order_and_fused_engine():
    engines = ['a', 'b', 'c', 'd', 'e']
    orders = [run.engine_order(engines, number, True) for number in (1, 2, 3)]
    assert orders == [engines, engines[::-1], ['c', 'd', 'e', 'a', 'b']]
    assert run.engine_order(engines, 2) == ['b', 'c', 'd', 'e', 'a']
    assert run.FUSED_ENGINE in run.VTSFM_ENGINES


@pytest.mark.parametrize('adapter,horizons,contexts', [
    ('toto2', '1', '1'), ('moirai2', '1', '0'), ('timesfm25', '1', '1'),
])
def test_fused_engine_enables_each_supported_option(tmp_path, monkeypatch, adapter, horizons, contexts):
    command, env, settings = _launch(tmp_path, monkeypatch, adapter, run.FUSED_ENGINE, trace_calls=True)
    assert (env['VTSFM_FUSE_HORIZONS'], env['VTSFM_FUSE_CONTEXTS']) == (horizons, contexts)
    assert env['VTSFM_FORECAST_BATCH_TRACE'].endswith('calls.jsonl')
    assert command[command.index('--max-num-seqs') + 1] == '16' and settings['max_active_slots'] == 16


@pytest.mark.parametrize('shared', [False, True])
def test_scaling_options_change_only_their_own_arms(tmp_path, monkeypatch, shared):
    for name in 'fv':
        (tmp_path / name).mkdir()
    monkeypatch.setenv('VTSFM_BENCH_NATIVE_FAST_SCALING', '1')  # Inherited settings must not change any arm.
    import requests
    from vtsfm.adapters import get_adapter

    monkeypatch.setattr(requests.Session, 'get', lambda *args, **kwargs: SimpleNamespace(
        status_code=200, raise_for_status=lambda: None, json=lambda: {
            'model_revision': get_adapter('toto2').model_revision,
            'runtime': {'uuid': 'GPU-test', 'torch_allow_tf32': False,
                        'fast_unit_scaling': 'stride-aware' if shared else '0'}}))
    _, env, settings = _launch(tmp_path / 'f', monkeypatch, 'toto2', 'fastapi', baseline_fast_scaling=shared)
    assert env.get('VTSFM_BENCH_NATIVE_FAST_SCALING') == settings.get('native_fast_scaling') == ('1' if shared else None)
    _, env, settings = _launch(tmp_path / 'v', monkeypatch, 'toto2', 'vtsfm-whole', baseline_fast_scaling=shared,
                               toto_unit_scaling='0' if shared else None)
    assert 'VTSFM_BENCH_NATIVE_FAST_SCALING' not in env and 'native_fast_scaling' not in settings
    assert env.get('VTSFM_TOTO_FAST_UNIT_SCALING') == ('0' if shared else None)


def test_own_mps_server_is_not_foreign_only_when_opted_in(monkeypatch, tmp_path):
    import os
    from types import SimpleNamespace

    from benchmarks.engines import run

    proc = tmp_path / 'proc'
    for pid, program in ((41, b'/usr/bin/nvidia-cuda-mps-server'), (42, b'python3')):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / 'cmdline').write_bytes(program + b'\0-x\0')
    real_path = run.Path
    monkeypatch.setattr(run, 'Path', lambda value: real_path(proc) if value == '/proc' else real_path(value))
    nvml = SimpleNamespace(nvmlDeviceGetComputeRunningProcesses=lambda gpu: [SimpleNamespace(pid=41), SimpleNamespace(pid=42)],
                           nvmlDeviceGetGraphicsRunningProcesses=lambda gpu: [], NVMLError_NotSupported=RuntimeError)
    monkeypatch.delenv('VTSFM_BENCH_OWN_MPS', raising=False)
    assert run._gpu_pids(nvml, 0) == [41, 42]
    monkeypatch.setenv('VTSFM_BENCH_OWN_MPS', '1')
    assert run._gpu_pids(nvml, 0) == [42]
    monkeypatch.setattr(os, 'getuid', lambda: -1)  # another user's server still counts
    assert run._gpu_pids(nvml, 0) == [41, 42]
