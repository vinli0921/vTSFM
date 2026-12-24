"""Route actual CPU tensors to a fake fixed forecast owner, without CUDA or weights."""

import itertools
from unittest.mock import Mock

import pytest

torch = pytest.importorskip('torch')
from vtsfm.adapters.timesfm25.graph_config import CHILLER_GRAPH_SHAPE, FORECAST_GRAPH_SHAPE, FUSED_GRAPH_SHAPE  # noqa: E402
from vtsfm.adapters.timesfm25.graph_serving import ServingFixedForecast  # noqa: E402


@pytest.mark.parametrize('shape', [FORECAST_GRAPH_SHAPE, CHILLER_GRAPH_SHAPE])
def test_ragged_and_unmatched_shapes_fall_back_before_a_fixed_replay(shape):
    rows, width, horizon = shape
    router = ServingFixedForecast('dense-graph', shape)
    owner = Mock(replay_count=0)
    router.owner = owner
    # Matching non-contiguous inputs must reach the owner as contiguous rows.
    context = torch.arange(width * rows, dtype=torch.float32).reshape(width, rows).T
    ragged = context.clone()
    ragged[0, 0] = torch.nan

    for history, length in ((context[:1], horizon), (context[:, :-1], horizon),
                            (context, horizon - 1), (ragged, horizon)):
        assert router.try_forecast(history, length) is None
    owner.run.assert_not_called()
    assert (router.fallbacks, router.calls, router.graph_replays) == (4, 0, 0)

    forecast = object()

    def replay(history, *, prevalidated):
        assert history.is_contiguous() and prevalidated
        torch.testing.assert_close(history, context)
        owner.replay_count += 1
        return forecast

    owner.run.side_effect = replay
    assert router.try_forecast(context, horizon) is forecast
    owner.run.assert_called_once()
    assert router.snapshot()['shape'] == shape
    assert (router.fallbacks, router.calls, router.graph_replays) == (4, 1, 1)


def test_matching_shape_requires_a_warmed_owner():
    rows, width, horizon = FORECAST_GRAPH_SHAPE
    router = ServingFixedForecast('dense-graph')
    with pytest.raises(RuntimeError, match='owner was not initialized'):
        router.try_forecast(torch.ones(rows, width), horizon)
    assert (router.fallbacks, router.calls, router.graph_replays) == (0, 0, 0)


@pytest.mark.parametrize('rows', [1, 2, 3, 4])
def test_timesfm_w3_graph_repeats_only_unused_rows_and_returns_compact_output(rows):
    router = ServingFixedForecast('dense-graph', FUSED_GRAPH_SHAPE)
    owner = Mock(replay_count=0)
    router.owner = owner
    context = torch.arange(rows * 2048, dtype=torch.float32).reshape(2048, rows).T

    def replay(history, *, prevalidated):
        assert history.is_contiguous() and prevalidated
        torch.testing.assert_close(history[:rows], context)
        torch.testing.assert_close(history[rows:], context[:1].expand(4 - rows, -1))
        owner.replay_count += 1
        return history[:, None, :96].clone()

    owner.run.side_effect = replay
    result = router.try_forecast(context, 96, request_rows=(1,) * rows)
    torch.testing.assert_close(result, context[:, None, :96])
    assert result.untyped_storage().nbytes() == result.numel() * result.element_size()
    assert router.try_forecast(torch.zeros(5, 2048), 96) is None
    invalid = context.clone()
    invalid[0, 0] = torch.nan
    assert router.try_forecast(invalid, 96, request_rows=(1,) * rows) is None
    assert (router.calls, router.graph_replays, router.fallbacks) == (1, 1, 2)


@pytest.mark.parametrize('shape,rows,partition', [
    (FUSED_GRAPH_SHAPE, 4, None), (FUSED_GRAPH_SHAPE, 4, (1, 2, 1)),
    (FUSED_GRAPH_SHAPE, 3, (1, 2)), (FUSED_GRAPH_SHAPE, 2, (2,)),
    (FORECAST_GRAPH_SHAPE, 2, (1, 1)), (CHILLER_GRAPH_SHAPE, 5, (2, 3)),
])
def test_fixed_graph_declines_incompatible_request_partitions(shape, rows, partition):
    # A matching tensor shape can still have the wrong projection batch sizes.
    router = ServingFixedForecast('dense-graph', shape)
    context = torch.ones(rows, shape[1])
    kwargs = {} if partition is None else {'request_rows': partition}
    assert router.try_forecast(context, shape[2], prevalidated=True, **kwargs) is None
    assert (router.calls, router.graph_replays, router.fallbacks) == (0, 0, 1)


def _dynamic_router(monkeypatch, limit, clock=None, free=8 * 1024**3):
    """Return a dynamic router with stub owners and the list of captured layouts."""
    from vtsfm.adapters.timesfm25.graph_serving import DynamicFixedForecast

    built = []

    class Owner:
        def __init__(self, runtime, example, horizon, *, backend, capture, warmups, request_rows):
            assert (backend, capture, warmups) == ('dense', True, 1)
            if example.shape[1] == 96:
                raise torch.OutOfMemoryError('capture')
            self.key, self.replay_count, self.closed = (request_rows, example.shape[1], horizon), 0, False
            built.append(self.key)

        def run(self, context, *, prevalidated):
            assert prevalidated and context.is_contiguous() and not self.closed
            self.replay_count += 1
            return context[:, None, :1] + self.key[2]

        def close(self):
            self.closed = True

    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free, free))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    # By default every call follows an idle gap, so the third call of a layout captures.
    router = DynamicFixedForecast(limit, clock=clock or itertools.count().__next__, owner_type=Owner)
    with pytest.raises(RuntimeError, match='not initialized'):
        router.try_forecast(torch.ones(1, 64), 8)
    router.runtime = object()
    return router, built


def test_dynamic_forecast_captures_repeated_layouts_and_evicts_the_least_recent(monkeypatch):
    router, built = _dynamic_router(monkeypatch, limit=2)
    context = torch.ones(3, 64)

    # The first two calls of a layout run eagerly; the third captures and replays.
    assert router.try_forecast(context, 8, request_rows=(1, 2)) is None
    assert router.try_forecast(context, 8, request_rows=(1, 2)) is None
    torch.testing.assert_close(router.try_forecast(context, 8, request_rows=(1, 2)), context[:, None, :1] + 8)
    assert built == [((1, 2), 64, 8)]
    # The same rows split across requests differently is another layout.
    assert router.try_forecast(context, 8, request_rows=(2, 1)) is None
    # Ragged, oversized and unvalidated non-finite inputs never count toward a capture.
    ragged = context.clone()
    ragged[0, 0] = torch.nan
    for _ in range(4):
        assert router.try_forecast(ragged, 8) is None
        assert router.try_forecast(torch.ones(17, 64), 8) is None
        assert router.try_forecast(context, 1025) is None
    assert built == [((1, 2), 64, 8)]

    for horizon in (16, 32):
        for _ in range(3):
            router.try_forecast(context, horizon)
    # The third layout evicted the first, which needs two eager calls again.
    assert built == [((1, 2), 64, 8), ((3,), 64, 16), ((3,), 64, 32)]
    assert router.try_forecast(context, 8, request_rows=(1, 2)) is None
    # A capture that runs out of memory keeps its layout eager.
    for _ in range(5):
        assert router.try_forecast(torch.ones(1, 96), 8) is None
    snapshot = router.snapshot()
    assert (snapshot['resident_graphs'], snapshot['evictions'], snapshot['failed_captures']) == (1, 2, 1)
    assert (snapshot['capture_attempts'], snapshot['graph_replays'], snapshot['calls']) == (4, 3, 3)
    owners = list(router.owners.values())
    router.close()
    assert all(owner.closed for owner in owners) and not router.owners


def test_dynamic_forecast_defers_captures_while_busy_and_respects_free_memory(monkeypatch):
    now = [0.0]
    router, built = _dynamic_router(monkeypatch, limit=4, clock=lambda: now[0])
    context = torch.ones(1, 64)
    # Back-to-back calls: the capture waits for the ninth hit.
    for call in range(8):
        assert router.try_forecast(context, 8) is None
        router.finished()
        now[0] += 0.001
    assert not built and router.snapshot()['deferred_captures'] == 6
    assert router.try_forecast(context, 8) is not None
    # After an idle gap the third call captures.
    for call in range(3):
        now[0] += 1.0
        result = router.try_forecast(context, 16)
        router.finished()
    assert result is not None and built == [((1,), 64, 8), ((1,), 64, 16)]

    low, built = _dynamic_router(monkeypatch, limit=4, free=1024**3)
    for _ in range(4):
        assert low.try_forecast(context, 8) is None
    assert not built and low.snapshot()['failed_captures'] == 1 and low.snapshot()['capture_attempts'] == 0
