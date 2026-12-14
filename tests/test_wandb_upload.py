"""CPU checks for the A100 W&B round uploaders and their harness hooks (#120)."""

import json
import subprocess
import sys

import pytest

from benchmarks import wandb_phase_b, wandb_upload
from benchmarks.wandb_upload import parity_tag


@pytest.mark.parametrize('ok,tag', [(True, 'parity-pass'), (False, 'parity-fail'), (None, 'parity-unchecked')])
def test_parity_tag_follows_the_harness_decision(ok, tag):
    assert parity_tag(ok) == tag


def test_dry_run_does_not_need_wandb(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, 'wandb', None)  # any import of wandb now fails
    args = type('Args', (), {'dry_run': True, 'project': 'p', 'entity': None, 'root': tmp_path, 'revision': 'abc'})
    assert wandb_upload._init(args, group='g', name='n', config={}) is None
    assert json.loads(capsys.readouterr().out) == {'group': 'g', 'name': 'n'}
    result = wandb_phase_b.upload(args, wandb_upload._init)  # empty results directory
    assert result['uploaded'] == 0


def test_dry_run_cli_runs_without_wandb_installed(tmp_path):
    code = ("import sys; sys.modules['wandb'] = None; sys.argv = ['x', '--dry-run', 'phase-b', sys.argv[1], "
            "'--revision', 'abc']; from benchmarks.wandb_upload import main; main()")
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _point(arm, rep, **metrics):
    return wandb_phase_b._point('g', 'toto2', arm, 'b1-c512-h96', rep, metrics)


def _rows(monkeypatch, points, pairs):
    monkeypatch.setattr(wandb_phase_b, 'PAIRS', {'g': pairs})
    printed = []
    monkeypatch.setattr(wandb_phase_b, 'print', lambda text: printed.append(json.loads(text)), raising=False)
    args = type('Args', (), {'revision': 'abc'})
    wandb_phase_b.upload_summaries(args, lambda *a, **k: None, points)
    return printed[0]['rows'] if printed else []


def test_summary_memory_delta_uses_matching_telemetry(monkeypatch):
    points = [_point('serial', 1, wall_s=10., peak_nvml_mib=1000.), _point('batched', 1, wall_s=2., peak_nvml_mib=1200.),
              _point('a', 1, request_per_s=10., peak_resident_gpu_bytes=3 * 2**20),
              _point('b', 1, request_per_s=20., peak_resident_gpu_bytes=5 * 2**20),
              _point('c', 1, request_per_s=10.), _point('d', 1, request_per_s=20., peak_alloc_mib=50.)]
    rows = _rows(monkeypatch, points, [('serial', 'batched'), ('a', 'b'), ('c', 'd')])
    by_pair = {(row[5], row[6]): row for row in rows}
    assert by_pair['serial', 'batched'][9] == 5. and by_pair['serial', 'batched'][14] == 200.
    assert by_pair['a', 'b'][14] == 2.
    assert by_pair['c', 'd'][14] is None  # one arm has no telemetry: no fabricated delta


def test_stride_aware_toto_arm_reaches_the_summary(monkeypatch):
    points = [_point('upstream-scaling', 1, request_per_s=10.), _point('stride-aware-scaling', 1, request_per_s=11.)]
    rows = _rows(monkeypatch, points, wandb_phase_b.PAIRS['toto-unit-scaling'])
    assert [(row[5], row[6]) for row in rows] == [('upstream-scaling', 'stride-aware-scaling')]
    assert wandb_phase_b.ROLES['toto-unit-scaling']['stride-aware-scaling'] == 'optimized'


def test_log_summary_uses_the_true_median(monkeypatch):
    logged = {}

    class Run:
        def log(self, values):
            logged.update(values)

        summary = type('Summary', (), {'update': lambda self, values: None})()

        def finish(self):
            pass

    monkeypatch.setitem(sys.modules, 'wandb', type('W', (), {'Table': staticmethod(lambda **kwargs: kwargs)}))
    wandb_upload.log_summary(Run(), ['x'], [[1]] * 4, [1., 2., 3., 4.])
    assert logged['median_speedup'] == 2.5


@pytest.mark.parametrize('optimized,baseline,expected', [(110., 100., 10.), (5., None, None), (5., 0., None), (None, 3., None)])
def test_p99_change_is_guarded(optimized, baseline, expected):
    result = wandb_upload.p99_change_pct(optimized, baseline)
    assert result == pytest.approx(expected) if expected is not None else result is None


def test_phase_b_parity_follows_recorded_status():
    assert wandb_phase_b._parity_ok([]) is None
    assert wandb_phase_b._parity_ok([{'max_abs_error': 3e-4}]) is True  # compare_response accepted it
    assert wandb_phase_b._parity_ok([{'max_abs_error': 1e-6}, {'status': 'failed', 'max_abs_error': 1e-6}]) is False


def test_calibration_parity_uses_compare_status(tmp_path):
    (tmp_path / 'anomaly-calibration').mkdir()
    base = tmp_path / 'anomaly-calibration'
    for arm in ('serial', 'batched'):
        (base / f'{arm}.json').write_text(json.dumps({'train': 2048, 'holdout': 96, 'wall_s': 1.}))
    # A tiny max error must not hide a failed label or tolerance check.
    (base / 'parity.json').write_text(json.dumps({'parity': 'fail', 'max_abs_error': 0.0, 'labels_equal': False}))
    batched = [p for p in wandb_phase_b.anomaly_calibration(tmp_path) if p['arm'] == 'batched'][0]
    assert batched['parity_ok'] is False


def test_calibration_compare_keeps_mismatches_visible():
    np = pytest.importorskip('numpy')
    from benchmarks.wandb_calibration import compare_arrays

    assert compare_arrays(np.zeros(3), np.zeros(4))['max_abs_error'] is None
    inf = compare_arrays(np.array([1., np.inf]), np.array([1., 1e300]))
    assert inf['nonfinite'] == 1 and not inf['allclose'] and inf['max_abs_error'] is None
    assert not compare_arrays(np.array([np.nan, 1.]), np.array([1., 1.]))['nan_mask_equal']
    same = compare_arrays(np.array([np.nan, 1.]), np.array([np.nan, 1. + 1e-7]))
    assert same['allclose'] and not same['exact'] and same['max_abs_error'] == pytest.approx(1e-7)


@pytest.mark.parametrize('value,slots', [(None, 4), ('1', 1), ('4', 4)])
def test_engine_slots(value, slots):
    from benchmarks.engines.run import engine_slots

    assert engine_slots({} if value is None else {'VTSFM_ENGINE_SLOTS': value}) == slots


@pytest.mark.parametrize('value', ['0', '5', 'two'])
def test_engine_slots_rejects_invalid_values(value):
    from benchmarks.engines.run import engine_slots

    with pytest.raises(ValueError, match='VTSFM_ENGINE_SLOTS'):
        engine_slots({'VTSFM_ENGINE_SLOTS': value})


@pytest.mark.parametrize('mode,fast,shims,ok', [
    ('0', False, 0, True), ('0', True, 2, False), ('1', True, 2, True),
    ('stride-aware', True, 2, True), ('stride-aware', True, 0, False),
])
def test_toto_scaling_probe(mode, fast, shims, ok):
    from benchmarks.toto_compile import toto_scaling_matches

    scope = {'unit_scaling_mode': mode, 'fast_unit_scaling': fast, 'installed_shims': ['s'] * shims}
    assert toto_scaling_matches(scope, mode) is ok


def test_perf_parity_record_mode():
    from model_integration_support import compare_or_record

    case = {'name': 'c', 'data': {'inputs': [{'target': [1., 2.]}],
                                  'parameters': {'prediction_length': 1, 'quantile_levels': [0.5]}}}
    expected = [[[0.]] * 9]
    expected[0][4] = [1.]
    body = {'data': {'predictions': [{'0.5': [1.5]}]}}
    with pytest.raises(AssertionError):
        compare_or_record(body, case, expected, environment={})
    result = compare_or_record(body, case, expected, environment={'VTSFM_PERF_PARITY': 'record'})
    assert result['status'] == 'failed' and result['max_abs_error'] == pytest.approx(0.5)
    assert result['rtol'] == result['atol'] == 1e-4


def test_record_mode_keeps_tolerance_and_rejects_malformed_data():
    from model_integration_support import compare_or_record

    case = {'name': 'c', 'data': {'inputs': [{'target': [1., 2.]}],
                                  'parameters': {'prediction_length': 2, 'quantile_levels': [0.5]}}}
    expected = [[[0., 0.]] * 9]
    values = [0.01, 2e10]
    body = {'data': {'predictions': [{'0.5': values}]}}
    env = {'VTSFM_PERF_PARITY': 'record'}
    record = compare_or_record(body, case, expected, environment=env)
    assert record['status'] == 'failed' and record['compared_values'] == 2
    assert record['rtol'] == record['atol'] == 1e-4
    assert record['max_abs_error'] == 2e10
    values[1] = float('nan')
    with pytest.raises(AssertionError, match='finite number'):
        compare_or_record(body, case, expected, environment=env)


def test_empty_phase_b_rejects_sdk_write(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'benchmarks.wandb_upload',
                             'phase-b', str(tmp_path), '--revision', 'abcdef0'],
                            capture_output=True, text=True, env={'WANDB_MODE': 'offline'})
    assert result.returncode != 0 and 'No Phase B measurements' in result.stderr
