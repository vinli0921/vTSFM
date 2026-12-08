"""Manual A100 qualification for native Moirai quantile rounds over V1 HTTP."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest

import test_routing_engine
from test_timesfm_http_batching import _case, _post, _wait_for_submission
from test_timesfm_lifecycle import _disconnectable
from test_timesfm_continuous import _arm, _empty, _events, _release, _rpc, _server, _wait

gpu = test_routing_engine.gpu
ROOT = Path(__file__).resolve().parents[1]
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(os.environ.get('VTSFM_RUN_MOIRAI_CONTINUOUS') != '1',
    reason='Set VTSFM_RUN_MOIRAI_CONTINUOUS=1 on an idle Linux A100')]


def test_native_parity_staggered_arrivals_cancellation_and_capacity(gpu, tmp_path, monkeypatch):
    from model_integration_support import compare_response

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', '1')
    levels = tuple(i / 10 for i in range(1,10))
    data = {
        'peer': _case('peer', (79, 81), -1., horizon=1024, quantiles=levels),
        'other': _case('other', (81,), 1., horizon=1024, quantiles=levels),
        'short': _case('short', (32,), 2., horizon=64, quantiles=(.2, .8)),
        'partial': _case('partial', (33,), 4., horizon=65, quantiles=levels),
        'max': _case('max', (7168,) * 8, -0.5, horizon=1024, quantiles=levels),
    }
    manifest = [{'name': label, 'data': value} for label, value in data.items()]
    cases, native = tmp_path/'cases.json', tmp_path/'native.json'
    cases.write_text(json.dumps(manifest))
    subprocess.run([sys.executable, str(ROOT/'tests/model_integration_support.py'), '--adapter', 'moirai2',
                    '--cases', str(cases), '--output', str(native)], check=True,
        env={**os.environ, 'VTSFM_TEST_PRECISION': 'fp32', 'NVIDIA_TF32_OVERRIDE': '0'})
    expected = {r['case']['name']: r['expected'] for r in json.loads(native.read_text())['cases']}
    checks = []

    def check(label, predictions):
        checks.append(compare_response({'data': {'predictions': predictions}}, {'name':label, 'data':data[label]},
                                       expected[label]))

    with _server(tmp_path/'worker', gpu, adapter='moirai2', slots=3, queue_limit=4) as server:
        def post(label, identity):
            return _post(server['url'], server['model'], identity, data[label])

        ctl, url = server['control'], server['url']
        # Start equal-round owners together, then enqueue short work behind the first
        # block. The trace records interleaving and independently sized native calls.
        _arm(server, 'prefill')
        with ThreadPoolExecutor(max_workers=3) as clients:
            ctl.post(url + '/pause', params={'mode':'keep'}, timeout=10).raise_for_status()
            pending = {}
            try:
                for label in ('peer', 'other'):
                    pending[label] = clients.submit(post, label, 'join-' + label)
                    _wait_for_submission(server['log'], 'join-' + label, pending[label])
                ctl.post(url+'/resume', timeout=10).raise_for_status()
                _wait(lambda: (server['gate']/'prefill-entered').exists(), 'Missing joint Moirai prefill')
                pending['short'] = clients.submit(post, 'short', 'join-short')
                _wait_for_submission(server['log'], 'join-short', pending['short'])
                _release(server)
                for label, future in pending.items():
                    check(label, future.result(timeout=120))
            finally:
                _release(server)
                ctl.post(url+'/resume', timeout=10).raise_for_status()
        _empty(server)
        steps = [e for e in _events(server['trace']) if e['event'] == 'step']
        parents = {'pooling-join-peer', 'pooling-join-other'}
        assert all(len(e['request_ids']) == 1 for e in steps)
        assert parents <= {e['request_ids'][0] for e in steps if e['stage'] == 'decode'}
        assert any(e['active_rows'] >= 3 for e in steps)
        ends = {wire:e['end_ns'] for e in steps for wire in e['finished_ids']}
        assert ends['pooling-join-short'] < min(ends[k] for k in parents)

        _arm(server,'decode')
        connection = _disconnectable(url, server['model'], 'cancel-round', data['peer'])
        try:
            _wait(lambda: (server['gate']/'decode-entered').exists(), 'Moirai never entered a recursive round')
            with ThreadPoolExecutor(max_workers=1) as clients:
                waiting = clients.submit(post, 'other', 'surviving')
                try:
                    _wait_for_submission(server['log'], 'surviving', waiting)
                    connection.shutdown(socket.SHUT_RDWR)
                    connection.close()
                finally:
                    _release(server)
                check('other', waiting.result(timeout=120))
        finally:
            _release(server)
            connection.close()
        assert _empty(server)['tensor_bytes'] == 0
        assert any(e.get('reason') == 'cancel' and 'pooling-cancel-round' in e['request_ids']
                   for e in _events(server['trace']))
        bad = _case('invalid', (12,), 0., horizon=64, quantiles=levels)
        bad['inputs'][0]['target'][3] = None
        rejection = ctl.post(url+'/pooling', json={'model':server['model'], 'task':'plugin', 'data':bad}, timeout=20)
        assert 400 <= rejection.status_code < 500
        assert _empty(server)['tensor_bytes'] == 0
        check('partial', post('partial','slot-reused'))
        # Separate full-envelope ownership/peak check. All 8 rows participate in 16 rounds.
        _rpc(server, 'bench_memory_reset')
        peaks = []
        for i in range(3):
            check('max', post('max', f'max-{i}'))
            empty = _empty(server)
            assert not empty['tensor_bytes'] and not empty['cache_bytes']
            peaks.append(_rpc(server, 'bench_memory_stats'))
        assert len({s['allocated_bytes'] for s in peaks}) == 1
        (tmp_path/'moirai-block-evidence.json').write_text(json.dumps({'native_parity': checks,
            'maximum_wave_allocator': peaks, 'short_and_peer_completion_ns': ends}, indent=2))


@pytest.mark.skipif(os.environ.get('VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH') != '1',
                    reason='Enable the experimental Moirai recursive graph')
def test_moirai_graph_replay_cancellation_and_max_fallback(gpu, tmp_path, monkeypatch):
    from model_integration_support import compare_response

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', '1')
    levels = tuple(i / 10 for i in range(1, 10))
    data = {
        'first': _case('first', (512, 512), -1., horizon=1024, quantiles=levels),
        'changed': _case('changed', (512, 512), 3., horizon=1024, quantiles=levels),
        'fallback': _case('fallback', (1536,), 1., horizon=129, quantiles=levels),
        'max': _case('max', (7168,) * 8, -0.5, horizon=1024, quantiles=levels),
    }
    cases, native = tmp_path / 'cases.json', tmp_path / 'native.json'
    cases.write_text(json.dumps([{'name': label, 'data': request} for label, request in data.items()]))
    subprocess.run([sys.executable, str(ROOT / 'tests/model_integration_support.py'), '--adapter', 'moirai2',
                    '--cases', str(cases), '--output', str(native)], check=True,
                   env={**os.environ, 'VTSFM_TEST_PRECISION': 'fp32', 'NVIDIA_TF32_OVERRIDE': '0'})
    expected = {r['case']['name']: r['expected'] for r in json.loads(native.read_text())['cases']}
    assert expected['first'] != expected['changed']
    checks = []

    with _server(tmp_path / 'worker', gpu, adapter='moirai2') as server:
        def check(label, request_id):
            observed = _post(server['url'], server['model'], request_id, data[label])
            checks.append(compare_response({'data': {'predictions': observed}},
                                           {'name': label, 'data': data[label]}, expected[label],
                                           atol=1e-4, rtol=1e-4))
            assert _empty(server)['tensor_bytes'] == 0

        assert _rpc(server, 'moirai_block_graph_replays')['replays'] == 0
        for i, (label, replays) in enumerate((('first', 15), ('changed', 30), ('fallback', 30), ('first', 45))):
            check(label, f'graph-{i}')
            assert _rpc(server, 'moirai_block_graph_replays')['replays'] == replays

        before_cancel = _rpc(server, 'bench_memory_stats')
        # The probe pauses after advance returns, after it submits the first graph replay.
        _arm(server, 'decode')
        connection = _disconnectable(server['url'], server['model'], 'cancel-graph', data['changed'])
        try:
            _wait(lambda: (server['gate'] / 'decode-entered').exists(), 'Graph decode gate was not reached')
            connection.shutdown(socket.SHUT_RDWR)
            connection.close()
            _wait(lambda: 'Aborted request(s) pooling-cancel-graph-' in server['log'].read_text(errors='replace'),
                  'Client disconnect did not abort the graph request')
        finally:
            _release(server)
            connection.close()

        canceled_state = _empty(server)
        assert canceled_state['tensor_bytes'] == 0
        events = _events(server['trace'])
        assert any(e.get('reason') == 'cancel' and 'pooling-cancel-graph' in e['request_ids'] for e in events)
        assert all('pooling-cancel-graph' not in e.get('finished_ids', []) for e in events)
        canceled_replays = _rpc(server, 'moirai_block_graph_replays')['replays']
        assert 45 < canceled_replays < 60
        after_cancel = _rpc(server, 'bench_memory_stats')
        assert after_cancel['allocated_bytes'] == before_cancel['allocated_bytes']

        # Exercise the maximum eager fallback while the worker still owns the graph.
        maximum_waves = []
        for i in range(3):
            _rpc(server, 'bench_memory_reset')
            check('max', f'graph-resident-max-{i}')
            assert _rpc(server, 'moirai_block_graph_replays')['replays'] == canceled_replays
            maximum_waves.append(_rpc(server, 'bench_memory_stats'))
        assert len({wave['allocated_bytes'] for wave in maximum_waves}) == 1

        check('first', 'graph-after-max')
        final_replays = _rpc(server, 'moirai_block_graph_replays')['replays']
        assert final_replays == canceled_replays + 15
        after_recovery = _rpc(server, 'bench_memory_stats')
        assert after_recovery['allocated_bytes'] == maximum_waves[-1]['allocated_bytes']

    (tmp_path / 'moirai-graph-evidence.json').write_text(json.dumps({
        'native_parity': checks, 'replays_after_cancel': canceled_replays,
        'canceled_state': canceled_state, 'allocator_before_cancel': before_cancel,
        'allocator_after_cancel': after_cancel, 'maximum_wave_allocator': maximum_waves,
        'replays_after_recovery': final_replays, 'allocator_after_recovery': after_recovery,
    }, indent=2))
