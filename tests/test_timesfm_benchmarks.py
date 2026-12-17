"""CPU checks for the TimesFM comparison drivers."""

import sys
from runpy import run_module
from types import SimpleNamespace

import pytest

from benchmarks import timesfm_chiller_graph_http as chiller
from benchmarks import timesfm_flip_ablation as ablation
from benchmarks import timesfm_full_graph, timesfm_native_kv
from benchmarks import toto_compile


@pytest.mark.parametrize('arm', ['eager', 'core', 'wide', 'whole', 'positioned-eager', 'positioned'])
def test_timesfm_comparison_uses_same_layout_across_scopes(tmp_path, arm):
    args = toto_compile.parse_args(['--adapter', 'timesfm25', '--arm', arm,
                                    '--output', str(tmp_path), '--data-dir', str(tmp_path)])
    assert args.timesfm_flip_layout == 'split-linear'


@pytest.mark.parametrize('adapter,arm,layout', [
    ('timesfm25', 'eager', 'packed'),
    ('timesfm25', 'positioned', 'split'),
    ('toto2', 'eager', 'split-linear'),
])
def test_invalid_comparison_rejected_before_launch(tmp_path, adapter, arm, layout):
    with pytest.raises(SystemExit, match='2'):
        toto_compile.parse_args(['--adapter', adapter, '--arm', arm, '--timesfm-flip-layout', layout,
                                 '--output', str(tmp_path), '--data-dir', str(tmp_path)])


def test_chiller_uses_same_layout_for_eager_and_fixed_owners(monkeypatch):
    monkeypatch.delenv(chiller.FLIP_LAYOUT_ENV, raising=False)
    args = SimpleNamespace(port=18579, gpu_memory_utilization=.35, gpu=0)
    for mode in chiller.MODES:
        _, environment = chiller._server(args, mode, chiller.GEOMETRY)
        assert environment[chiller.FLIP_LAYOUT_ENV] == 'split-linear'
        assert environment.get(chiller.GRAPH_MODE_ENV) == (None if mode == 'split-linear-eager' else mode)


def test_chiller_rejects_graph_captured_with_singleton_projection_sizes():
    state = dict(mode='dense-graph', shape=[5, 512, 96], setup={'request_rows': [1] * 5},
                 calls=0, graph_replays=0, fallbacks=0, capture_attempts=1,
                 fixed_pool_bytes=0, leased_cache_bytes=0)
    with pytest.raises(AssertionError, match='request'):
        chiller._check_route(state, 'dense-graph', ready=True)
    state['setup']['request_rows'] = [5]
    chiller._check_route(state, 'dense-graph', ready=True)


def test_probe_detects_compilation_inside_the_forecast_dispatcher(monkeypatch):
    monkeypatch.setitem(sys.modules, 'vtsfm.benchmark_memory', SimpleNamespace(MemoryMetrics=object))
    probe = run_module('benchmarks.compile_worker')['CompileMetrics']

    class Runtime:
        compile_scope = 'whole'
        flip_layout = 'split-linear'
        model = SimpleNamespace(forward=SimpleNamespace(_torchdynamo_orig_callable=object()))
        _forecast = None
        _forecast_body = SimpleNamespace(_torchdynamo_orig_callable=object())

    worker = probe()
    worker.model_runner = SimpleNamespace(get_model=lambda: SimpleNamespace(runtime=Runtime()))
    assert worker.bench_timesfm_compile_scope()['compile_targets'] == ['whole']
    Runtime.model.forward = None
    assert not worker.bench_timesfm_compile_scope()['compile_targets']


def test_chiller_records_native_misses_and_refuses_timing():
    expected = [[[1.0]] * 9]
    data = {'inputs': [{'target': [1.0]}],
            'parameters': {'prediction_length': 1, 'quantile_levels': chiller.LEVELS}}
    wrong = {'data': {'predictions': [{str(level): [0.] for level in chiller.LEVELS}]}}
    record = {}
    with pytest.raises(AssertionError, match='exceeds tolerance'):
        chiller._comparison(wrong, {'name': 'flow', 'data': data}, expected, record)
    assert record['outside_tolerance'] == 9
    assert record['qualified'] is False


def test_flip_ablation_excludes_warmups_and_reverses_order():
    calls = []
    forecasts = {key: lambda key=key: calls.append(key) for key in ('split', 'split-linear')}
    samples = {key: [] for key in forecasts}
    ablation.measure(forecasts, samples, warmups=2, timed_calls=3, rounds=2,
                     synchronize=lambda: None, check_gpu=lambda: None)
    assert calls == ['split'] * 5 + ['split-linear'] * 10 + ['split'] * 5
    for key in forecasts:
        assert len(samples[key]) == 6


def test_flip_ablation_records_both_layouts_and_rejects_post_timing_drift():
    import numpy as np

    expected = np.zeros((1, 9, 1))
    results = iter([expected, expected, expected, expected, expected, expected + 1])

    def forecast():
        values = next(results)
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: values))

    record = {}
    code = ablation.compare_arms({'split': forecast, 'split-linear': forecast}, expected, record,
                                 warmups=0, timed_calls=1, rounds=1,
                                 synchronize=lambda: None, check_gpu=lambda: None)
    assert code == 3
    assert record['arms']['split-vector-assembly']['parity']['status'] == 'passed'
    changed = record['arms']['split-linear-vector-assembly']
    assert changed['parity']['status'] == 'failed'
    assert changed['pre_parity']['status'] == 'passed'
    assert changed['post_parity']['misses'] == 9
    assert len(changed['direct_samples_ms']) == 1


def test_interrupted_ablation_retains_samples_without_a_speed_claim():
    import numpy as np

    expected = np.zeros((1, 9, 1))
    result = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: expected))
    calls = iter([result, result])
    record = {}
    with pytest.raises(StopIteration):
        ablation.compare_arms({'split': lambda: next(calls)}, expected, record,
                              warmups=0, timed_calls=2, rounds=1,
                              synchronize=lambda: None, check_gpu=lambda: None)
    arm = record['arms']['split-vector-assembly']
    assert len(arm['direct_samples_ms']) == 1
    assert 'direct_p50_ms' not in arm


@pytest.mark.parametrize('benchmark', [timesfm_full_graph, timesfm_native_kv])
@pytest.mark.parametrize('key, value', [
    ('VTSFM_TIMESFM_FLIP_LAYOUT', 'packed'),
    ('VTSFM_TIMESFM_FLIP_LAYOUT', 'split'),
    ('VTSFM_PRECISION', 'bf16'),
    ('VTSFM_PRECISION', 'tf32'),
    ('VTSFM_FORECAST_EXECUTION', 'compile'),
    ('VTSFM_TIMESFM_COMPILE_SCOPE', 'positioned-eager'),
    ('VTSFM_TIMESFM_EAGER_PATCH_STATS', '1'),
])
def test_device_comparisons_refuse_mismatched_settings_before_launch(monkeypatch, tmp_path, benchmark, key, value):
    monkeypatch.setenv(key, value)
    monkeypatch.setenv('VTSFM_RUN_TIMESFM_NATIVE_KV', '1')
    monkeypatch.setenv('TRITON_F32_DEFAULT', 'ieee')
    output = tmp_path / 'run'
    monkeypatch.setattr(sys, 'argv', ['benchmark', '--output', str(output)])
    monkeypatch.setattr(benchmark, '_orchestrate', lambda args: pytest.fail('Cannot launch this layout'))
    with pytest.raises(SystemExit, match='2'):
        benchmark.main()
    assert not output.exists()
