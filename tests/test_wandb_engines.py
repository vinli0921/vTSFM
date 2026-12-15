"""Exercise W&B uploads against qualified engine reports without a W&B login."""

import argparse
import json
import sys
from types import SimpleNamespace

import pytest

from benchmarks import wandb_upload
from test_engine_report import _run, _save


@pytest.fixture
def runs(monkeypatch):
    recorded = []

    def init(**kwargs):
        history = {}
        recorded.append({**kwargs, 'history': history})
        return SimpleNamespace(log=history.update, summary={}, finish=lambda: None)

    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(init=init, Table=lambda **kwargs: kwargs))
    return recorded


def _upload(*roots, summary_only=False):
    wandb_upload.upload_engines(argparse.Namespace(
        roots=roots, revision='2e13348', summary_only=summary_only, report_json=roots[0].parent / 'report.json',
        project='test', entity='test', dry_run=False))


def test_base64_launch_settings_and_separate_moirai_summary(tmp_path, runs):
    root = tmp_path / 'run'
    _run(root, payload_form='base64', engines=('fastapi', 'vtsfm-whole', 'vtsfm-moirai-univariate'))
    path = root / 'manifest.json'
    manifest = json.loads(path.read_text())
    cases = json.loads((root / 'cases.json').read_text())
    cases['workloads'] = {'w1': ['case']}
    manifest['case_manifest_sha256'] = _save(root / 'cases.json', cases)
    for server in manifest['servers']:
        if server['engine'].startswith('vtsfm'):
            server['settings'].update(max_active_slots=2, forecast_batch_rows=8)
    _save(path, manifest)

    _upload(root)
    assert len(runs) == 11
    for run in runs:
        assert 'main' not in run['tags']
        assert 'base64' in run['name']
        assert run['config']['payload'] == 'base64'
    univariate = next(r for r in runs if r['config'].get('backend') == 'vtsfm-moirai-univariate')
    config = univariate['config']
    assert (config['attention'], config['slots'], config['forecast_batch_rows']) == ('univariate', 2, 8)
    assert (config['batch_rows'], config['context'], config['horizon']) == (1, 2048, 96)
    assert 'parity-pass' in univariate['tags']
    summaries = [r for r in runs if r['job_type'] == 'summary']
    assert {(r['config']['baseline'], r['config']['optimized']) for r in summaries} == {
        ('fastapi', 'vtsfm-whole'), ('vtsfm-whole', 'vtsfm-moirai-univariate')}
    assert all(r['history']['cells'] == 1 for r in summaries)


def test_legacy_report_defaults_to_json_and_preserves_run_name(tmp_path, runs):
    root = tmp_path / 'run'
    _run(root, engines=('vtsfm-whole', 'fastapi'))
    _upload(root)
    assert len(runs) == 7
    assert all(r['config']['payload'] == 'json' for r in runs)
    assert any(r['name'] == 'end-to-end/moirai2/optimized/W1-W1-rep1' for r in runs)
    assert runs[-1]['history']['median_speedup'] == pytest.approx(.7)


@pytest.mark.parametrize('problem', ['empty', 'failed', 'mixed', 'duplicate'])
def test_invalid_inputs_fail_before_wandb_init(tmp_path, runs, problem):
    root = tmp_path / 'run'
    roots = [root]
    if problem != 'empty':
        _run(root, change_plan=problem == 'failed', engines=('fastapi', 'vtsfm-whole'))
    if problem == 'mixed':
        roots.append(tmp_path / 'base64')
        _run(roots[1], payload_form='base64', engines=('fastapi', 'vtsfm-whole'))
    if problem == 'duplicate':
        roots.append(root)
    with pytest.raises(SystemExit):
        _upload(*roots)
    assert not runs
    assert (tmp_path / 'report.json').exists()


@pytest.mark.parametrize('problem', ['partial', 'unmatched', 'rejected', 'slots'])
def test_incomplete_comparisons_have_no_speedup(tmp_path, runs, problem):
    root = tmp_path / 'run'
    _run(root, engines=('fastapi', 'vtsfm-whole'))
    manifest = json.loads((root / 'manifest.json').read_text())
    if problem == 'partial':
        manifest['servers'] = manifest['servers'][:2]
    elif problem == 'unmatched':
        manifest['servers'][0]['round'] = 4
    elif problem == 'slots':
        manifest['servers'][1]['settings']['max_active_slots'] = 1
    else:
        path = root / 'round-1-fastapi' / 'W1' / 'point.json'
        point = json.loads(path.read_text())
        point['samples'][0].update(status='rejected', http_status=503)
        point.update(rejected=1, completed=99)
        _save(path, point)
    _save(root / 'manifest.json', manifest)
    _upload(root)
    assert runs and all(r['job_type'] != 'summary' for r in runs)
    if problem == 'partial':
        assert all('smoke' in r['tags'] and r['config']['smoke_only'] for r in runs)
    with pytest.raises(SystemExit, match='summary'):
        _upload(root, summary_only=True)
