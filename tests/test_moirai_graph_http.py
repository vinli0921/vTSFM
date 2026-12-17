"""CPU checks for the paired Moirai HTTP benchmark."""

from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from benchmarks import moirai_graph_http as bench
from vtsfm.adapters.moirai2.spec import FORECAST_GRAPH_ENV, MOIRAI_ATTENTION_ENV


def test_trials_use_same_worker_settings_except_graph(monkeypatch):
    monkeypatch.delenv(FORECAST_GRAPH_ENV, raising=False)
    monkeypatch.setenv(MOIRAI_ATTENTION_ENV, 'univariate')
    eager, baseline = bench.server(SimpleNamespace(port=18001), 'eager')
    graph, replay = bench.server(SimpleNamespace(port=18001), 'graph')
    for command in (eager, graph):
        assert command.count('--no-async-scheduling') == 1
        command.remove('--no-async-scheduling')
    assert eager == graph
    assert eager[eager.index('--max-num-seqs') + 1] == '1'
    assert FORECAST_GRAPH_ENV not in baseline
    assert replay.pop(FORECAST_GRAPH_ENV) == '1'
    assert replay == baseline
    assert baseline['VTSFM_PRECISION'] == 'fp32'
    assert baseline['NVIDIA_TF32_OVERRIDE'] == '0'
    assert baseline['VTSFM_FORECAST_EXECUTION'] == 'eager'
    assert 'VTSFM_FORECAST_BATCH_ROWS' not in baseline


def test_case_variants_preserve_timed_input_and_detect_fixture_changes(tmp_path, monkeypatch):
    data = {'inputs': [{'target': [float(i)] * 512} for i in range(5)],
            'parameters': {'prediction_length': 96, 'quantile_levels': [q / 10 for q in range(1, 10)]}}
    manifest = tmp_path / 'cases.json'
    manifest.write_text(json.dumps({'cases': [{'name': bench.CASE, 'data': data}]}))
    with pytest.raises(ValueError, match='Chiller request'):
        bench.cases(manifest)
    monkeypatch.setattr(bench, 'DATA_SHA256', sha256(bench.encode(data)).hexdigest())
    original, values, permuted, short, ragged = bench.cases(manifest)
    assert original['data'] == data
    assert values['data']['inputs'][1]['target'] != data['inputs'][1]['target']
    assert [row['target'][0] for row in permuted['data']['inputs']] == [4, 3, 2, 1, 0]
    assert short['data']['parameters']['prediction_length'] == 33
    assert [len(row['target']) for row in ragged['data']['inputs']] == [512, 512, 511, 512, 512]


def test_route_deltas_exclude_diagnostic_calls_and_reject_recapture_or_fallback():
    before = dict(calls=6, graph_replays=4, fallbacks=2, capture_attempts=1)
    after = dict(calls=111, graph_replays=109, fallbacks=2, capture_attempts=1)
    assert bench.routes(before, after, True, count=105)['graph_replays'] == 105
    assert bench.routes(before, before, False, count=105)['graph_replays'] == 0
    fallback = dict(before, calls=7, fallbacks=3)
    assert bench.routes(before, fallback, True, fallback=True)['fallbacks'] == 1
    for invalid in (dict(after, capture_attempts=2), dict(after, graph_replays=108, fallbacks=3)):
        with pytest.raises(AssertionError, match='Unexpected execution path'):
            bench.routes(before, invalid, True, count=105)


def test_ratio_uses_matching_payloads_and_median_rates():
    rates = {'eager': [20, 5, 10], 'graph': [30, 25, 20]}
    points = [dict(mode=mode, repetition=i, timed_payload_sha256='same',
                   measurements={'1': {'measurement': {'request_per_s': rates[mode][i - 1]}}})
              for i, order in enumerate(bench.ORDERS, 1) for mode in order]
    assert bench.summarize(points)['speedup'] == 2.5
    with pytest.raises(AssertionError, match='paired HTTP trials'):
        bench.summarize(points[:-1])
    points[-1]['timed_payload_sha256'] = 'changed'
    with pytest.raises(AssertionError, match='request differed'):
        bench.summarize(points)
