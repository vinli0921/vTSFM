"""CPU checks for the Toto HTTP replay comparison."""

from types import SimpleNamespace

import pytest

from benchmarks import toto_replay_http as replay


def snapshot(counts, *, fallbacks=0):
    keys = {f'{row}x2048x96': count for row, count in counts.items()}
    shape = [next(iter(counts)), 2048, 96] if len(counts) == 1 else None
    return dict(mode='cuda-graph', shape=shape, capture_attempts=len(keys), setup={'seconds': 1.},
                graph_replays=sum(counts.values()), replays_by_shape=keys, fallbacks=fallbacks)


def test_fused_coverage_excludes_warmup_and_counts_requests_across_shapes():
    point = dict(completed=10,
                 worker_before={'graph': snapshot({1: 5, 2: 1, 3: 0, 4: 0})},
                 worker_after={'graph': snapshot({1: 6, 2: 2, 3: 1, 4: 1})})
    assert replay.replayed_requests('fused', point) == 10
    point['worker_after']['graph']['fallbacks'] = 1
    with pytest.raises(ValueError, match='without fallback'):
        replay.replayed_requests('fused', point)


def test_fused_rejects_missing_capture_and_incomplete_coverage():
    point = dict(completed=4,
                 worker_before={'graph': snapshot({1: 0, 2: 0, 3: 0, 4: 0})},
                 worker_after={'graph': snapshot({1: 1, 2: 1, 3: 0, 4: 0})})
    with pytest.raises(ValueError, match='every timed request'):
        replay.replayed_requests('fused', point)
    point['worker_after']['graph'] = snapshot({4: 1})
    with pytest.raises(ValueError, match='graph counters'):
        replay.replayed_requests('fused', point)


@pytest.mark.parametrize('arm,rows,hits,misses,covered', [('graph', 4, 59, 32, 236), ('graph1', 1, 8, 73, 8)])
def test_fixed_graph_fallback_counts_calls_separately_from_requests(arm, rows, hits, misses, covered):
    point = dict(completed=300, worker_before={'graph': snapshot({rows: 3})},
                 worker_after={'graph': snapshot({rows: hits + 3}, fallbacks=misses)})
    assert replay.replayed_requests(arm, point) == covered
    point['worker_after']['graph']['fallbacks'] = 0
    with pytest.raises(ValueError, match='fallback'):
        replay.replayed_requests(arm, point)


def test_summary_pools_arrival_latencies_and_drain_time_and_rejects_parity_failures():
    def trial(wall, sojourn):
        sample = dict(series=1, sojourn_s=sojourn, latency_s=.01, untimed_parity={'compared_values': 864})
        return dict(status='passed', failed=0, rejected=0, parity_failures=0, offered=1, completed=1,
                    load='poisson', elapsed_wall_s=wall, samples=[sample], peak_resident_gpu_bytes=2**20)

    points = [trial(1., .1), trial(3., .3)]
    result = replay.summarize('fastapi', points)
    assert result['req_s'] == .5
    assert result['p99_ms'] == pytest.approx(298)
    points[-1]['parity_failures'] = 1
    with pytest.raises(ValueError, match='failed HTTP'):
        replay.summarize('fastapi', points)


def test_replay_cannot_be_enabled_for_a_control(tmp_path):
    with pytest.raises(ValueError, match='Toto whole-forecast'):
        replay.run.run_http(SimpleNamespace(adapter='toto2'), 'fastapi', tmp_path / 'server',
                            None, {}, {}, '', {}, 1, toto_forecast_graph='fused')
