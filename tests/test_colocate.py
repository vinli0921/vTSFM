"""CPU checks for co-located (multi-model, one GPU) benchmark runs."""

import json
import threading
from types import SimpleNamespace

import pytest

from benchmarks.engines import colocate, colocate_report, run


def test_barrier_releases_every_party_at_one_start(tmp_path):
    starts = {}

    def party(name):
        starts[name] = run.Barrier(tmp_path, 3, name, timeout=10, lead_s=.05).wait('r1-x-p0-start')

    threads = [threading.Thread(target=party, args=(name,)) for name in ('a', 'b', 'c')]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
    assert len(starts) == 3 and len(set(starts.values())) == 1
    # A barrier that was already met returns at once, which lets a failed runner catch up.
    assert run.Barrier(tmp_path, 3, 'a', timeout=1).wait('r1-x-p0-start') == starts['a']


def test_barrier_stops_on_abort_and_timeout(tmp_path):
    (tmp_path / 'abort').write_text('peer failed\n')
    with pytest.raises(RuntimeError, match='aborted'):
        run.Barrier(tmp_path, 2, 'a', timeout=5).wait('k')
    (tmp_path / 'abort').unlink()
    with pytest.raises(TimeoutError):
        run.Barrier(tmp_path, 2, 'a', timeout=.1).wait('other')


def test_co_located_windows_have_equal_length():
    args = SimpleNamespace(requests=100, colocate_duration_s=30.)
    assert run.point_requests(dict(load='poisson', rate=6.8), args) == 204
    assert run.point_requests(dict(load='mixed-burst', rate=None), args) == 100
    assert run.point_requests(dict(load='poisson', rate=6.8), SimpleNamespace(requests=100)) == 100


def test_peer_monitor_accepts_only_processes_under_the_coordinator(monkeypatch):
    class Error(Exception):
        pass

    pids = [11, 12]
    nvml = SimpleNamespace(NVMLError_NotSupported=Error,
                           nvmlDeviceGetComputeRunningProcesses=lambda gpu: [
                               SimpleNamespace(pid=p, usedGpuMemory=p * 1000) for p in pids],
                           nvmlDeviceGetGraphicsRunningProcesses=lambda gpu: [])
    base = SimpleNamespace(nvml=nvml, gpu='gpu', uuid='GPU-1', index=0, used=lambda: 7)
    tree = {11: 100, 12: 100, 13: 999}  # pid -> ancestor
    monkeypatch.setattr(run, '_owned', lambda pid, root: tree.get(pid) == root or pid == root)
    peers = run.PeerMonitor(base, 100)
    peers.assert_idle()
    # Memory counts only this runner's processes (11 here), not its peer's (12).
    monkeypatch.setattr(run.os, 'getpid', lambda: 100)
    tree[12] = 200
    assert peers.used() == 11_000
    tree[12] = 100
    guarded = run.ServingMonitor(peers, SimpleNamespace(pid=555))
    guarded.verify()
    pids.append(13)
    with pytest.raises(RuntimeError, match=r'\[13\]'):
        peers.assert_idle()
    with pytest.raises(RuntimeError, match='Foreign GPU processes'):
        guarded.verify()


def test_failed_point_still_releases_peers(tmp_path, monkeypatch):
    phases = []
    monitor = SimpleNamespace(verify=lambda: None, used=lambda: 1, conflicts=[])
    args = SimpleNamespace(requests=2, seed=0, nsys=None, timeout=1, payload_form='json')
    case = {'name': 'case', 'data': {'inputs': [{'item_id': 's', 'target': [0.0]}]}}
    point = dict(load='sequential', names=['case'], case_group='W1', workload='W1', rate=None)

    def broken(data):
        raise ValueError('warmup failed')

    monkeypatch.setattr(run, 'native_comparison', lambda *a: None)
    run.measure(tmp_path / 'W1', point, {'case': case}, 'model', args, 1, monitor, lambda _: {},
                engine='native', native=SimpleNamespace(predict_array=broken), reference={'case': None},
                sync=phases.append, key='r1-native-p0')
    assert phases == ['start', 'end']
    result = json.loads((tmp_path / 'W1' / 'point.json').read_text())
    assert result['status'] == 'failed' and result['colocate_key'] == 'r1-native-p0'


def test_measure_meets_peers_around_the_timed_window(tmp_path, monkeypatch):
    events = []
    monitor = SimpleNamespace(verify=lambda: None, used=lambda: 1, conflicts=[])
    args = SimpleNamespace(requests=3, seed=0, nsys=None, timeout=1, payload_form='json')
    case = {'name': 'case', 'data': {'inputs': [{'item_id': 's', 'target': [0.0]}]}}
    point = dict(load='sequential', names=['case'], case_group='W1', workload='W1', rate=None)
    monkeypatch.setattr(run, 'native_comparison', lambda *a: None)
    run.measure(tmp_path / 'W1', point, {'case': case}, 'model', args, 1, monitor, lambda _: {},
                engine='native', native=SimpleNamespace(predict_array=lambda data: events.append('call')),
                reference={'case': None}, sync=events.append, key='k')
    # Three warmup calls, the start barrier, three timed calls, then the end barrier.
    assert events == ['call'] * 3 + ['start'] + ['call'] * 3 + ['end']


def _config(tmp_path):
    return dict(output=str(tmp_path / 'out'), engines=['fastapi', 'vtsfm-whole-wide-fused'], workloads=['w3'],
                total_rates=[20, 40], duration_s=30, rounds=3, args=['--precision', 'fp32'],
                models={'toto2': dict(python='/t/python', cases='t.json', share=.5, args=['--baseline-fast-scaling']),
                        'moirai2': dict(python='/m/python', cases='m.json', share=.5, reference_dir='/refs/m')})


def test_coordinator_builds_matching_runner_commands(tmp_path):
    config = colocate.load_config(_write(tmp_path / 'c.json', _config(tmp_path)))
    output = tmp_path / 'out'
    command = colocate.runner_command(config, 'toto2', {**config['models']['toto2'], 'reference_dir': '/refs/t'}, output)
    joined = ' '.join(command)
    assert command[:3] == ['/t/python', '-m', 'benchmarks.engines.run']
    assert '--rates 10.0 20.0' in joined and '--colocate-parties 2' in joined
    assert '--colocate-duration-s 30' in joined and '--reference-dir /refs/t' in joined
    assert command[-1] == '--baseline-fast-scaling'
    reference = colocate.runner_command(config, 'toto2', config['models']['toto2'], output, reference_only=True)
    assert '--reference-only' in reference and '--colocate-dir' not in reference
    assert '--baseline-fast-scaling' not in reference


def test_gpu_lease_gives_each_runner_the_socket_and_its_target(tmp_path):
    config = _config(tmp_path)
    config['gpu_lease'] = dict(targets_ms=dict(toto2=67, moirai2=39))
    config = colocate.load_config(_write(tmp_path / 'c.json', config))
    output = tmp_path / 'out'
    joined = ' '.join(colocate.runner_command(config, 'moirai2', config['models']['moirai2'], output))
    assert f'--gpu-lease {output / "gpu-lease.sock"} --gpu-lease-target-ms 39' in joined
    plain = colocate.load_config(_write(tmp_path / 'p.json', _config(tmp_path)))
    assert '--gpu-lease' not in colocate.runner_command(plain, 'moirai2', plain['models']['moirai2'], output)


@pytest.mark.parametrize('change,error', [
    (lambda c: c['models'].pop('moirai2'), 'at least two'),
    (lambda c: c['models']['toto2'].update(share=.7), 'sum to 1'),
    (lambda c: c.update(total_rates=[20, 20]), 'unique positive'),
    (lambda c: c.update(gpu_lease=dict(targets_ms=dict(toto2=67))), 'every model'),
    (lambda c: c.update(gpu_lease=dict(targets_ms=dict(toto2=67, moirai2=0))), 'every model'),
    (lambda c: c['models']['toto2'].update(env={'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE': 40}), 'string values'),
])
def test_coordinator_refuses_bad_configs(tmp_path, change, error):
    config = _config(tmp_path)
    change(config)
    with pytest.raises(ValueError, match=error):
        colocate.load_config(_write(tmp_path / 'c.json', config))


def _write(path, data):
    path.write_text(json.dumps(data))
    return path


def _point(key, rate, sojourns, parity_error_at=None, rejected=0):
    samples = []
    for index, value in enumerate(sojourns):
        sample = dict(index=index, status='passed', sojourn_s=value)
        if index == parity_error_at:
            sample['parity_error'] = 'mismatch'
        samples.append(sample)
    samples += [dict(index=len(samples) + i, status='rejected', sojourn_s=None) for i in range(rejected)]
    return dict(colocate_key=key, rate=rate, samples=samples, offered=len(samples), completed=len(sojourns),
                rejected=rejected, failed=0, parity_failures=int(parity_error_at is not None))


def test_report_counts_misses_and_cost(tmp_path):
    run_dir = tmp_path / 'run'
    config = dict(duration_s=10, total_rates=[2], models={'toto2': dict(share=.5), 'moirai2': dict(share=.5)})
    run_dir.mkdir()
    _write(run_dir / 'colocate.json', dict(config=config))
    points = {'toto2': _point('r1-vtsfm-whole-wide-p0', 1., [.1, .2, .5, 2.], parity_error_at=0),
              'moirai2': _point('r1-vtsfm-whole-wide-p0', 1., [.05, .05], rejected=2)}
    for model, point in points.items():
        directory = run_dir / model / 'round-1-vtsfm-whole-wide' / 'W3-1'
        directory.mkdir(parents=True)
        _write(directory / 'point.json', point)
    config, loaded = colocate_report.load_points(run_dir)
    rows = colocate_report.summarize(config, loaded, {'toto2': .1, 'moirai2': .05}, 3.6, targets=(5.,))
    (row,) = rows
    assert (row['engine'], row['index'], row['total_rate']) == ('vtsfm-whole-wide', 0, 2)
    # Toto: limit 0.5 s; the mismatch and the 2 s reply miss, so 2 of 4 hit.
    assert row['models']['toto2']['share'][5.] == .5
    # Moirai: both replies hit, both rejections miss.
    assert row['models']['moirai2']['share'][5.] == .5
    assert row['worst_share'][5.] == .5
    assert row['goodput'][5.] == pytest.approx(.4)
    assert row['cost_per_million'][5.] == pytest.approx(3.6 / (.4 * 3600) * 1e6)
    text = colocate_report.render(config, rows, {'toto2': .1, 'moirai2': .05}, 3.6, targets=(5.,))
    assert '| vtsfm-whole-wide | 2 | 50% | 50% | 50% | 0.4 |' in text


def test_each_runner_gets_only_its_own_extra_env(tmp_path, monkeypatch):
    config = _config(tmp_path)
    config['models']['toto2']['reference_dir'] = '/refs/t'
    config['models']['toto2']['env'] = {'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE': '40'}
    started = {}

    class Child:
        returncode = 0

        def __init__(self, command, env, **_):
            started[command[0]] = env

        def poll(self):
            return 0

    monkeypatch.setattr(colocate.subprocess, 'Popen', Child)
    monkeypatch.setattr(colocate.subprocess, 'check_output', lambda *a, **k: 'abc\n')
    monkeypatch.delenv('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE', raising=False)
    colocate.main([str(_write(tmp_path / 'c.json', config))])
    assert started['/t/python']['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] == '40'
    assert 'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE' not in started['/m/python']
