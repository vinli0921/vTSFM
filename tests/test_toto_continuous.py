"""Manual A100 Toto block-boundary, native parity and lifecycle checks over HTTP."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest

import test_routing_engine
from test_timesfm_continuous import _arm, _empty, _events, _release, _rpc, _server, _wait
from test_timesfm_http_batching import _case, _post, _run_wave, _wait_for_submission
from test_timesfm_lifecycle import _disconnectable


gpu = test_routing_engine.gpu
ROOT = Path(__file__).resolve().parents[1]
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(os.environ.get('VTSFM_RUN_TOTO_CONTINUOUS') != '1',
    reason='Set VTSFM_RUN_TOTO_CONTINUOUS=1 on an idle Linux GPU')]


def test_toto_native_parity_across_block_admission_cancellation_and_reuse(gpu, tmp_path, monkeypatch):
    from model_integration_support import compare_response

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_TOTO_BLOCKS', '1')
    monkeypatch.setenv('VTSFM_FORECAST_EXECUTION', 'eager')
    monkeypatch.setenv('VTSFM_PRECISION', 'fp32')
    levels = tuple(i / 10 for i in range(1, 10))
    data = {
        'long': _case('long', (79, 95), -1., horizon=1024, quantiles=levels),
        'short': _case('short', (64,), 2., horizon=768, quantiles=(.2, .8)),
        'replacement': _case('replacement', (129,), 3., horizon=769, quantiles=levels),
        'maximum': _case('maximum', (8192,) * 16, -0.5, horizon=1024, quantiles=levels),
    }
    cases, native = tmp_path / 'cases.json', tmp_path / 'native.json'
    cases.write_text(json.dumps([{'name': label, 'data': value} for label, value in data.items()]))
    subprocess.run([sys.executable, str(ROOT / 'tests/model_integration_support.py'), '--adapter', 'toto2',
                    '--cases', str(cases), '--output', str(native)], check=True,
                   env={**os.environ, 'VTSFM_TEST_PRECISION': 'fp32', 'NVIDIA_TF32_OVERRIDE': '0'})
    expected = {record['case']['name']: record['expected'] for record in json.loads(native.read_text())['cases']}
    checks = []

    def check(label, predictions):
        checks.append(compare_response({'data': {'predictions': predictions}}, {'name': label, 'data': data[label]},
                                       expected[label], atol=1e-4, rtol=1e-4))

    with _server(tmp_path / 'worker', gpu, adapter='toto2', slots=3, queue_limit=4) as server:
        def post(label, identity):
            return _post(server['url'], server['model'], identity, data[label])

        _arm(server, 'prefill')
        with ThreadPoolExecutor(max_workers=2) as clients:
            try:
                long = clients.submit(post, 'long', 'join-long')
                _wait(lambda: (server['gate'] / 'prefill-entered').exists(), 'Toto did not reach the first block')
                short = clients.submit(post, 'short', 'join-short')
                _wait_for_submission(server['log'], 'join-short', short)
                assert not long.done() and not short.done()
            finally:
                _release(server)
            check('long', long.result(timeout=120))
            check('short', short.result(timeout=120))
        assert _empty(server)['tensor_bytes'] == 0
        trace = _events(server['trace'])
        long_id, short_id = 'pooling-join-long', 'pooling-join-short'
        assert any(event['event'] == 'schedule' and {long_id, short_id} <= set(event['request_ids'])
                   for event in trace), 'The new request did not join the long request between blocks'
        for identity, expected_stages in ((long_id, ['prefill', 'decode']), (short_id, ['prefill'])):
            steps = [event for event in trace if event['event'] == 'step' and identity in event['request_ids']]
            assert [event['stage'] for event in steps] == expected_stages
            assert steps[-1]['finished_ids'] == [identity]

        _arm(server, 'prefill')
        connection = _disconnectable(server['url'], server['model'], 'cancel-with-cache', data['long'])
        try:
            _wait(lambda: (server['gate'] / 'prefill-entered').exists(), 'Toto did not retain its cache')
            connection.shutdown(socket.SHUT_RDWR)
            connection.close()
            connection = None
            with ThreadPoolExecutor(max_workers=1) as clients:
                replacement = clients.submit(post, 'replacement', 'replacement')
                try:
                    _wait_for_submission(server['log'], 'replacement', replacement)
                finally:
                    _release(server)
                check('replacement', replacement.result(timeout=120))
        finally:
            _release(server)
            if connection is not None:
                connection.close()
        assert _empty(server)['tensor_bytes'] == 0
        cancel_events = [event for event in _events(server['trace'])
                         if event['event'] == 'release' and event['reason'] == 'cancel']
        assert any('pooling-cancel-with-cache' in event['request_ids'] for event in cancel_events)
        check('long', post('long', 'long-after-cancel'))
        assert _empty(server)['tensor_bytes'] == 0

        _rpc(server, 'bench_memory_reset')
        peaks = []
        for index in range(2):
            check('maximum', post('maximum', f'maximum-{index}'))
            assert _empty(server)['tensor_bytes'] == 0
            peaks.append(_rpc(server, 'bench_memory_stats'))
        assert peaks[0]['allocated_bytes'] == peaks[1]['allocated_bytes']
        assert server['child'].poll() is None

    (tmp_path / 'toto-block-evidence.json').write_text(json.dumps({
        'native_parity': checks, 'maximum_wave_allocator': peaks, 'cancel_events': cancel_events,
        'interleaved_ids': [long_id, short_id],
    }, indent=2) + '\n')


@pytest.mark.skipif(os.environ.get('VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH') != '1',
                    reason='Opt in to the experimental Toto block graph')
def test_toto_graph_replay_through_two_scheduler_turns(gpu, tmp_path, monkeypatch):
    from model_integration_support import compare_response

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_TOTO_BLOCKS', '1')
    monkeypatch.setenv('VTSFM_FORECAST_EXECUTION', 'eager')
    monkeypatch.setenv('VTSFM_PRECISION', 'fp32')
    monkeypatch.setenv('VTSFM_TOTO_FAST_UNIT_SCALING', 'stride-aware')
    levels = tuple(i / 10 for i in range(1, 10))
    data = {'first': _case('first', (512, 512), -1., horizon=1024, quantiles=levels),
            'changed': _case('changed', (512, 512), 3., horizon=1024, quantiles=levels),
            'fallback': _case('fallback', (512, 447), 1., horizon=1024, quantiles=levels)}
    cases, native = tmp_path / 'cases.json', tmp_path / 'native.json'
    cases.write_text(json.dumps([{'name': label, 'data': request} for label, request in data.items()]))
    subprocess.run([sys.executable, str(ROOT / 'tests/model_integration_support.py'), '--adapter', 'toto2',
                    '--cases', str(cases), '--output', str(native)], check=True,
                   env={**os.environ, 'VTSFM_TEST_PRECISION': 'fp32', 'NVIDIA_TF32_OVERRIDE': '0'})
    expected = {r['case']['name']: r['expected'] for r in json.loads(native.read_text())['cases']}
    assert expected['first'] != expected['changed']
    checks = []

    def check(label, output):
        checks.append(compare_response({'data': {'predictions': output}}, {'name': label, 'data': data[label]},
                                       expected[label], atol=1e-4, rtol=1e-4))

    with _server(tmp_path / 'worker', gpu, adapter='toto2') as server:
        url, ctl, model = server['url'], server['control'], server['model']
        def stats():
            return _rpc(server, 'bench_toto_block_graph_stats')

        phases = ('prefill_replays', 'continuation_replays')
        assert stats()['replays'] == 0

        check('first', _post(url, model, 'warm-graph', data['first']))
        baseline = stats()
        wave = _run_wave(url, ctl, model, server['log'], 'graph-wave', ('first', 'changed'), data)
        for _, label, output in wave:
            check(label, output)
        shared = stats()
        for phase in phases:
            assert shared[phase] == baseline[phase] + len(wave)
        trace = _events(server['trace'])
        wave_ids = {identity for identity, _, _ in wave}
        assert any(event['event'] == 'schedule' and wave_ids <= set(event['request_ids']) for event in trace)
        for identity in wave_ids:
            steps = [event for event in trace if event['event'] == 'step' and identity in event['request_ids']]
            assert [event['stage'] for event in steps] == ['prefill', 'decode']
            assert steps[0]['cache_bytes'] > 0 and steps[-1]['finished_ids'] == [identity]
        assert _empty(server)['tensor_bytes'] == 0

        check('fallback', _post(url, model, 'fallback', data['fallback']))
        fallback = stats()
        for phase in phases:
            assert fallback[phase] == shared[phase]
        check('changed', _post(url, model, 'after-fallback', data['changed']))
        final = stats()
        for phase in phases:
            assert final[phase] == fallback[phase] + 1
        assert _empty(server)['tensor_bytes'] == 0

    (tmp_path / 'toto-block-graph-evidence.json').write_text(json.dumps({
        'native_parity': checks, 'before_wave': baseline, 'after_wave': shared,
        'after_fallback': fallback, 'final': final, 'interleaved_ids': sorted(wave_ids),
    }, indent=2) + '\n')
