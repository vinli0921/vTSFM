"""Exercise Phase B with small files in the formats written by the GPU harnesses."""

import json
from types import SimpleNamespace

import pytest

from benchmarks import wandb_phase_b as phase_b


def save(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values))


def dry_upload(root):
    runs = []

    def init(args, **kwargs):
        runs.append(kwargs)

    result = phase_b.upload(SimpleNamespace(root=root, revision='abc'), init)
    return result, [run for run in runs if run['job_type'] != 'summary']


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2', 'moirai2', None])
def test_continuous_keeps_adapter_and_reference_mode(tmp_path, adapter):
    folder = tmp_path / 'continuous-batching' / (adapter or '') / 'round2'
    save(folder / 'manifest.json', source_commit='abcdef', model='m', revision='weights',
         parity_reference_mode='whole', continuous_prefill_group_steps='0',
         gpu={'name': 'A100', 'driver': 'drv'}, packages={'torch': '2.14', 'vllm': '0.33'})
    for mode in ('single', 'whole', 'continuous'):
        save(folder / mode / 'saturated.json', offered=100, completed=100, failed=0, rejected=0,
             request_per_s=12., metrics_queue_mean_ms=3.5)
        save(folder / mode / 'warmup-saturated.json', offered=5)
    result, runs = dry_upload(tmp_path)
    assert result['by_group'] == {'whole-fusion': 2, 'continuous-batching': 2}
    assert result['summaries'] == {'whole-fusion': 1, 'continuous-batching': 1}
    for run in runs:
        cfg = run['config']
        assert cfg['adapter'] == (adapter or 'timesfm25')
        assert (cfg['gpu'], cfg['driver'], cfg['torch'], cfg['vllm']) == ('A100', 'drv', '2.14', '0.33')
        assert (cfg['commit'], cfg['model'], cfg['checkpoint']) == ('abcdef', 'm', 'weights')
        assert 'main' not in run['tags']
        expected = 'parity-unchecked' if cfg['arm'] in ('whole', '4-slot') else 'parity-pass'
        assert expected in run['tags']


@pytest.mark.parametrize('group,adapter,modes', [
    ('timesfm-chiller-graph', 'timesfm25', ('packed-eager', 'dense-eager', 'dense-graph')),
    ('timesfm-chiller-graph', 'timesfm25', ('split-linear-eager', 'dense-eager', 'dense-graph')),
    ('toto-graph', 'toto2', ('eager', 'graph')),
])
def test_chiller_graph_expands_client_counts_and_records_routes(tmp_path, group, adapter, modes):
    base = tmp_path / group
    save(base / 'manifest.json', git_revision='abc123', status='ok', gpu={'name': 'A100'})
    for mode in modes:
        path = base / f'repetition-1-{mode}'
        arms = {}
        for clients in (1, 4):
            save(path / f'requests-c{clients}.json', samples=[{'latency_s': .001}, {'latency_s': .003}])
            arms[str(clients)] = dict(
                clients=clients,
                measurement=dict(status='passed', requests=100, warmups=5, completed=100, request_per_s=20.),
                route_delta_warmup_and_timed={'graph_replays': 105 if mode.endswith('graph') else 0,
                                              'fallbacks': 0},
            )
        extra = {'native_parity_qualified': mode != 'packed-eager'} if adapter == 'timesfm25' else {}
        save(path / 'point.json', mode=mode, repetition=1, status='ok', geometry=[5, 512, 96],
             parity={'A': {'max_abs_error': 3e-4}}, measurements=arms,
             worker_environment={'VTSFM_TOTO_FAST_UNIT_SCALING': 'stride-aware'} if adapter == 'toto2' else {},
             **extra)
    points = phase_b.collect(tmp_path, 'abc')
    assert len(points) == len(modes) * 2
    assert {p['clients'] for p in points} == {1, 4}
    for p in points:
        assert p['adapter'] == adapter
        assert p['parity_ok'] == (p['arm'] != 'packed-eager')
        assert p['metrics']['p99_ms'] == pytest.approx(2.98)
        assert p['metrics']['graph_replays_including_warmups'] == (105 if p['arm'].endswith('graph') else 0)
        if adapter == 'toto2':
            assert p['config']['toto_unit_scaling_mode'] == 'stride-aware'
        else:
            layouts = {'packed-eager': 'packed', 'split-linear-eager': 'split-linear'}
            assert p['config']['timesfm_flip_layout'] == layouts.get(p['arm'], 'split')
    assert dry_upload(tmp_path)[0]['summaries'] == {'cuda-graph-replay': 2}


def test_flip_summary_keeps_packed_misses_separate_from_split_linear(tmp_path):
    arms = {}
    for layout in ('packed', 'split-linear', 'split'):
        for assembly in ('native', 'vector'):
            arms[f'{layout}-{assembly}-assembly'] = dict(
                direct_samples_ms=[1., 2.], direct_p50_ms=1.5,
                parity=dict(status='failed' if layout == 'packed' else 'passed',
                            values=4320, misses=69 if layout == 'packed' else 0))
    save(tmp_path / 'timesfm-flip-decode/flip.json', revision='abcdef', geometry=[5, 512, 96], arms=arms)
    result, runs = dry_upload(tmp_path)
    assert result['summaries'] == {'timesfm-flip-decode': 3}
    for run in runs:
        layout = run['config']['timesfm_flip_layout']
        assert run['config']['arm'].startswith(layout + '-')
        assert ('parity-fail' in run['tags']) == (layout == 'packed')
        if run['config']['arm'] == 'split-linear-vector-assembly':
            assert run['job_type'] == 'optimized'


def test_timesfm_direct_and_http_identify_the_same_native_reference(tmp_path):
    native = dict(model_id='timesfm', model_revision='weights')
    save(tmp_path / 'timesfm-flip-decode/flip.json', revision='abcdef', geometry=[5, 512, 96],
         archive_sha256='fixture', native=native, arms={'split-linear-vector-assembly': {}})
    base = tmp_path / 'timesfm-chiller-graph'
    save(base / 'manifest.json', git_revision='abcdef', provenance={'archived_native_sha256': 'fixture'})
    save(base / 'native-reference.json', **native)
    save(base / 'repetition-1-split-linear-eager/point.json', mode='split-linear-eager',
         repetition=1, geometry=[5, 512, 96], parity={}, measurements={'1': {'measurement': {'completed': 10}}})
    _, runs = dry_upload(tmp_path)
    assert len(runs) == 2
    for run in runs:
        cfg = run['config']
        assert (cfg['model'], cfg['checkpoint'], cfg['native_archive_sha256']) == ('timesfm', 'weights', 'fixture')
        assert cfg['parity_reference'] == 'native-fp32'


def test_chiller_worker_must_use_requested_packed_layout():
    from benchmarks import timesfm_chiller_graph_http as probe

    args = SimpleNamespace(port=18579, gpu=0, gpu_memory_utilization=.35)
    _, env = probe._server(args, 'split-linear-eager', probe.GEOMETRY)
    assert env[probe.FLIP_LAYOUT_ENV] == 'split-linear'
    assert probe.GRAPH_MODE_ENV not in env
    ready = dict(mode='default', flip_layout='split-linear', device_capability=[8, 0], setup=None, shape=None, calls=0,
                 graph_replays=0, fallbacks=0, capture_attempts=0, fixed_pool_bytes=0, leased_cache_bytes=0)
    probe._check_route(ready, 'split-linear-eager', ready=True)
    with pytest.raises(AssertionError):
        probe._check_route(dict(ready, flip_layout='packed'), 'split-linear-eager', ready=True)
    with pytest.raises(AssertionError):
        probe._check_route(dict(ready, device_capability=[9, 0]), 'split-linear-eager', ready=True)


def test_timesfm_original_graph_format_and_smoke(tmp_path):
    root = tmp_path / 'cuda-graph-replay'
    save(root / 'manifest.json', git_revision='abc999', packages={'torch': {'version': '2.14'}})
    for mode in ('dense-eager', 'dense-graph'):
        save(root / f'repetition-1-{mode}' / 'point.json', mode=mode, repetition=1, status='ok',
             rows=2, context=512, horizon=1024, requests=10, parity=[{'status': 'passed'}],
             measurement={'request_per_s': 7.}, route_delta_trials={'graph_replays': 10})
    result, runs = dry_upload(tmp_path)
    assert result['uploaded'] == 2
    assert not result['summaries']
    assert all('smoke' in run['tags'] and run['config']['torch'] == '2.14' for run in runs)


def test_compilation_reads_runtime_and_rejects_wrong_revision(tmp_path):
    folder = tmp_path / 'compile' / 'toto2-compile-r1' / 'toto2'
    save(folder / 'run.json', commit='abcdef', status='passed', model_id='model', model_revision='checkpoint',
         server_execution={'vtsfm': {'toto_unit_scaling_mode': 'stride-aware', 'toto_compile_scope': 'core'}})
    point = dict(case='assetops-b1-c512-h96', backend='vtsfm', status='passed', request_per_s=30.,
                 forecast_execution='compile', parity=[{'max_abs_error': .001, 'status': 'failed'}])
    save(folder / 'performance.json', points=[point], source_commit='abcdef')
    _, (run,) = dry_upload(tmp_path)
    assert 'parity-fail' in run['tags']
    assert run['config']['toto_compile_scope'] == 'core'
    assert run['config']['toto_unit_scaling_mode'] == 'stride-aware'
    assert run['config']['checkpoint'] == 'checkpoint'
    with pytest.raises(ValueError, match='revision'):
        phase_b.collect(tmp_path, 'wrong')


def test_summary_pairs_only_successful_matching_repeats(capsys):
    def point(arm, rep, rate, *, parity=True, status='ok', **metrics):
        return phase_b._point('compile', 'toto2', arm, 'b1-c512-h96', rep, dict(request_per_s=rate, **metrics),
                              parity_ok=parity, config={'status': status})

    points = [point('eager', n, 10 * n) for n in range(1, 6)]
    points.extend([point('compile', 1, 12), point('compile', 2, 100, parity=False),
                   point('compile', 3, 100, status='failed'), point('compile', 4, 100, rejected=1),
                   point('compile', 6, 100)])
    phase_b.upload_summaries(SimpleNamespace(revision='abc'), lambda *a, **kw: None, points)
    row, = json.loads(capsys.readouterr().out)['rows']
    assert row[9] == 1.2
    assert row[15] == 1


def test_whole_fusion_requires_matching_slot_counts_and_plans(tmp_path):
    from test_engine_report import _run, _save

    base = tmp_path / 'whole-fusion'
    base.mkdir()
    for slots in (1, 4):
        root = base / f'moirai2-slots{slots}'
        _run(root, engines=('vtsfm-whole',))
        path = root / 'manifest.json'
        manifest = json.loads(path.read_text())
        for server in manifest['servers']:
            server['settings']['max_active_slots'] = slots
        _save(path, manifest)
    points = phase_b.collect(tmp_path, '2e13348')
    args = SimpleNamespace(revision='2e13348')
    assert len(points) == 6
    assert phase_b.upload_summaries(args, lambda *a, **kw: None, points) == {'whole-fusion': 1}
    for point in points:
        if point['arm'] == '4-slot':
            point['config']['plan_sha256'] = 'different'
    assert not phase_b.upload_summaries(args, lambda *a, **kw: None, points)
    manifest['servers'][0]['settings']['max_active_slots'] = 1
    _save(path, manifest)
    with pytest.raises(ValueError, match='slot count'):
        phase_b.collect(tmp_path, '2e13348')


@pytest.mark.parametrize('adapter,flag', [('moirai2', 'VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH'),
                                          ('toto2', 'VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH')])
def test_block_graph_request_stays_with_the_continuous_arm(tmp_path, adapter, flag):
    from benchmarks.continuous import execution_settings

    folder = tmp_path / 'continuous-batching' / adapter / 'round1'
    save(folder / 'manifest.json', adapter=adapter, source_commit='abcdef', parity_reference_mode='whole')
    for mode in ('whole', 'continuous'):
        settings = execution_settings(adapter, mode, {flag: '1', 'WANDB_API_KEY': 'unused'})
        assert 'WANDB_API_KEY' not in settings
        save(folder / mode / 'saturated.json', offered=10, completed=10, server_execution=settings)
    points = {p['arm']: p for p in phase_b.continuous_batching(tmp_path)}
    assert points['continuous']['config']['block_graph_requested'] is True
    assert 'block_graph_requested' not in points['whole']['config']
    if adapter == 'toto2':
        assert points['continuous']['config']['toto_unit_scaling_mode'] == 'stride-aware'


def test_continuous_rejects_stale_result(tmp_path):
    folder = tmp_path / 'continuous-batching/toto2/round1'
    save(folder / 'manifest.json', adapter='toto2', source_commit='abc')
    save(folder / 'continuous/bursty.json', manifest_sha256='stale', offered=100, completed=100)
    with pytest.raises(ValueError, match='manifest'):
        phase_b.collect(tmp_path, 'abc')


def test_scaling_requires_the_referenced_measurement(tmp_path):
    folder = tmp_path / 'toto-unit-scaling/block1-scaling0'
    save(folder / 'run.json', arithmetic='0', revision='abc',
         points=[{'case': 'b1-c512-h96', 'timings': [{'clients': 1, 'raw': 'missing.json', 'request_per_s': 10}]}])
    with pytest.raises(FileNotFoundError):
        phase_b.collect(tmp_path, 'abc')
