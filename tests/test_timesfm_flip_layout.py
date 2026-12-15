"""CPU-only checks for the TimesFM split-flip serving selection."""

import pytest

from vtsfm.adapters.timesfm25.spec import COMPILE_SCOPE_ENV, FLIP_LAYOUT_ENV, TIMESFM25
from vtsfm.admission import FORECAST_LIMITS_ENV, resolve_adapter_limits
from vtsfm.cli import build_vllm_command
from vtsfm.precision import PRECISION_ENV, TF32_OVERRIDE_ENV


@pytest.mark.parametrize('precision', [None, 'fp32'])
def test_default_independent_forecast_preserves_native_projection_sizes(monkeypatch, precision):
    monkeypatch.delenv(FLIP_LAYOUT_ENV, raising=False)
    _, environment = build_vllm_command(adapter='timesfm25', forecast_precision=precision)
    assert environment.get(FLIP_LAYOUT_ENV) == 'split-linear'
    assert environment[PRECISION_ENV] == 'fp32'
    assert environment[TF32_OVERRIDE_ENV] == '0'


@pytest.mark.parametrize('options', [
    {'forecast_execution': 'compile'},
    {'forecast_precision': 'tf32'},
    {'continuous_batching': True},
    {'timesfm_forecast_mode': 'dense-graph'},
    {'timesfm_eager_patch_stats': True},
    {'forecast_batch_rows': 4, 'max_num_seqs': 2},
])
def test_specialized_modes_keep_packed_flips(monkeypatch, options):
    monkeypatch.delenv(FLIP_LAYOUT_ENV, raising=False)
    _, environment = build_vllm_command(adapter='timesfm25', **options)
    assert environment.get(FLIP_LAYOUT_ENV) == 'packed'


def test_independent_worker_requires_explicit_packing_for_wider_limits():
    environment = {PRECISION_ENV: 'fp32', FORECAST_LIMITS_ENV: '{"max_scheduled_requests":16}'}
    with pytest.raises(ValueError, match='exceeds validated ceiling 4.*VTSFM_TIMESFM_FLIP_LAYOUT=packed'):
        resolve_adapter_limits(TIMESFM25, environment)
    environment[FLIP_LAYOUT_ENV] = 'packed'
    assert resolve_adapter_limits(TIMESFM25, environment).max_scheduled_requests == 16


def test_split_flip_layout_allows_whole_compile(monkeypatch):
    monkeypatch.setenv(FLIP_LAYOUT_ENV, 'split')
    monkeypatch.setenv(COMPILE_SCOPE_ENV, 'whole')
    _, environment = build_vllm_command(adapter='timesfm25', forecast_execution='compile')
    assert environment[FLIP_LAYOUT_ENV] == 'split'
    assert environment[PRECISION_ENV] == 'fp32'
    assert environment[TF32_OVERRIDE_ENV] == '0'


@pytest.mark.parametrize('scope,kwargs', [
    ('core', {'forecast_precision': 'tf32'}),
    ('core', {'continuous_batching': True}),
    ('core', {'timesfm_forecast_mode': 'dense-graph'}),
    ('core', {'forecast_batch_rows': 4, 'max_num_seqs': 2}),
    ('positioned-eager', {}),
])
def test_split_flip_layout_rejects_unqualified_settings(monkeypatch, scope, kwargs):
    monkeypatch.setenv(FLIP_LAYOUT_ENV, 'split')
    monkeypatch.setenv(COMPILE_SCOPE_ENV, scope)
    with pytest.raises(ValueError, match='split flips require independent whole-forecast serving in FP32'):
        build_vllm_command(adapter='timesfm25', forecast_execution='eager', **kwargs)


def test_split_linear_layout_selects_eager_fp32(monkeypatch):
    monkeypatch.setenv(FLIP_LAYOUT_ENV, 'split-linear')
    _, environment = build_vllm_command(adapter='timesfm25', forecast_execution='eager')
    assert environment[FLIP_LAYOUT_ENV] == 'split-linear'
    assert environment[PRECISION_ENV] == 'fp32'
    assert environment[TF32_OVERRIDE_ENV] == '0'


def test_http_benchmark_rejects_split_linear_compilation_before_gpu_setup(monkeypatch, tmp_path, capsys):
    import sys
    from benchmarks import toto_compile

    output = tmp_path / 'run'
    monkeypatch.setattr(sys, 'argv', ['toto_compile', '--adapter', 'timesfm25', '--arm', 'core',
                                     '--timesfm-flip-layout', 'split-linear', '--output', str(output),
                                     '--data-dir', str(tmp_path)])
    with pytest.raises(SystemExit, match='2'):
        toto_compile.main()
    assert 'split-linear requires --arm eager' in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize('scope,kwargs', [
    ('core', {'forecast_execution': 'compile'}),
    ('whole', {'forecast_execution': 'compile'}),
    ('core', {'forecast_precision': 'tf32'}),
    ('core', {'continuous_batching': True}),
    ('core', {'timesfm_forecast_mode': 'dense-graph'}),
    ('core', {'forecast_batch_rows': 4, 'max_num_seqs': 2}),
    ('positioned-eager', {}),
])
def test_split_linear_layout_rejects_unqualified_settings(monkeypatch, scope, kwargs):
    monkeypatch.setenv(FLIP_LAYOUT_ENV, 'split-linear')
    monkeypatch.setenv(COMPILE_SCOPE_ENV, scope)
    with pytest.raises(ValueError, match='split-linear flips require independent eager whole-forecast serving in FP32'):
        build_vllm_command(adapter='timesfm25', **kwargs)


def test_other_adapters_ignore_timesfm_flip_layout(monkeypatch):
    monkeypatch.setenv(FLIP_LAYOUT_ENV, 'unsupported')
    with pytest.raises(ValueError, match=FLIP_LAYOUT_ENV):
        build_vllm_command(adapter='timesfm25')
    _, environment = build_vllm_command(adapter='toto2')
    assert FLIP_LAYOUT_ENV not in environment
