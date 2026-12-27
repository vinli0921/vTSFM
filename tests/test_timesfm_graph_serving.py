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
        def __init__(self, runtime, example, horizon, *, backend, capture, warmups, request_rows, stream=None):
            assert (backend, capture) == ('dense', True) and warmups in (1, 3)
            self.stream, self.warmups = stream, warmups
            if example.shape[1] == 96:
                raise torch.OutOfMemoryError('capture')
            assert torch.isfinite(example).all()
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
    # Stand-in private streams: record which were created.
    router.created = []

    def new_stream(device):
        router.created.append(object())
        return router.created[-1]

    router.new_stream = new_stream
    with pytest.raises(RuntimeError, match='not initialized'):
        router.try_forecast(torch.ones(1, 64), 128)
    router.runtime = Mock(model=Mock(p=32, o=128))
    return router, built


def test_dynamic_forecast_gives_live_owners_their_own_streams_and_reuses_closed_ones(monkeypatch):
    router, built = _dynamic_router(monkeypatch, limit=2)
    owners = []
    for width in (64, 128, 160, 192, 224):
        for _ in range(3):
            router.try_forecast(torch.ones(1, width), 128)
        owners.append(router.owners[((1,), width, 128)])
        # Destroying a graph clears the cuBLAS workspace of its capture stream, so live owners never share one.
        live = [owner.stream for owner in router.owners.values()]
        assert len(set(map(id, live))) == len(live)
    # The third capture reused the stream of the first owner, evicted just before it; at most limit + 1 streams exist.
    assert owners[0].closed and owners[2].stream is owners[0].stream
    assert len(router.created) <= router.limit + 1 and router.snapshot()['private_streams'] == len(router.created)
    router.close()
    assert sorted(map(id, router.free_streams)) == sorted(map(id, router.created))


def test_dynamic_forecast_returns_the_stream_of_a_failed_capture(monkeypatch):
    router, built = _dynamic_router(monkeypatch, limit=2)
    for _ in range(3):
        assert router.try_forecast(torch.ones(1, 96), 128) is None
    # The stub owner runs out of memory at width 96: the layout stays eager and its stream is free again.
    assert len(router.created) == 1 and router.free_streams == router.created and not router.owners
    for _ in range(3):
        router.try_forecast(torch.ones(1, 64), 128)
    assert router.owners[((1,), 64, 128)].stream is router.created[0] and len(router.created) == 1


def test_dynamic_forecast_captures_repeated_layouts_and_evicts_the_least_recent(monkeypatch):
    router, built = _dynamic_router(monkeypatch, limit=2)
    context = torch.ones(3, 64)

    # The first two calls of a layout run eagerly; the third captures and replays.
    assert router.try_forecast(context, 128, request_rows=(1, 2)) is None
    assert router.try_forecast(context, 128, request_rows=(1, 2)) is None
    torch.testing.assert_close(router.try_forecast(context, 128, request_rows=(1, 2)), context[:, None, :1] + 128)
    assert built == [((1, 2), 64, 128)]
    # The same rows split across requests differently is another layout.
    assert router.try_forecast(context, 128, request_rows=(2, 1)) is None
    # Ragged, oversized and unvalidated non-finite inputs never count toward a capture.
    ragged = context.clone()
    ragged[0, 0] = torch.nan
    for _ in range(4):
        assert router.try_forecast(ragged, 128) is None
        assert router.try_forecast(torch.ones(17, 64), 128) is None
        assert router.try_forecast(context, 1025) is None
    assert built == [((1, 2), 64, 128)]

    for horizon in (256, 384):
        for _ in range(3):
            router.try_forecast(context, horizon)
    # The third layout evicted the first, which needs two eager calls again.
    assert built == [((1, 2), 64, 128), ((3,), 64, 256), ((3,), 64, 384)]
    assert router.try_forecast(context, 128, request_rows=(1, 2)) is None
    # A capture that runs out of memory keeps its layout eager.
    for _ in range(5):
        assert router.try_forecast(torch.ones(1, 96), 128) is None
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
        assert router.try_forecast(context, 128) is None
        router.finished()
        now[0] += 0.001
    assert not built and router.snapshot()['deferred_captures'] == 6
    assert router.try_forecast(context, 128) is not None
    # After an idle gap the third call captures.
    for call in range(3):
        now[0] += 1.0
        result = router.try_forecast(context, 256)
        router.finished()
    assert result is not None and built == [((1,), 64, 128), ((1,), 64, 256)]

    low, built = _dynamic_router(monkeypatch, limit=4, free=1024**3)
    for _ in range(4):
        assert low.try_forecast(context, 128) is None
    assert not built and low.snapshot()['capture_attempts'] == 0
    # Low free memory is not a failed capture: the layout is retried after the usual eager calls.
    assert low.snapshot()['failed_captures'] == 0 and low.snapshot()['low_memory_skips'] == 1


def test_dynamic_forecast_keeps_owners_while_memory_is_short_and_retries_later(monkeypatch):
    free = [8 * 1024**3]
    router, built = _dynamic_router(monkeypatch, limit=2)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free[0], free[0]))
    for width in (64, 128):
        for _ in range(3):
            router.try_forecast(torch.ones(1, width), 128)
    resident = list(router.owners)
    free[0] = 1024**3
    # Repeated retries of a new layout while memory is short never evict the resident owners.
    for _ in range(9):
        assert router.try_forecast(torch.ones(1, 160), 128) is None
    snapshot = router.snapshot()
    assert list(router.owners) == resident and snapshot['evictions'] == 0
    assert (snapshot['low_memory_skips'], snapshot['failed_captures'], snapshot['capture_attempts']) == (3, 0, 2)
    # Once memory frees up, the layout captures after the usual eager calls, evicting the least recent owner.
    free[0] = 8 * 1024**3
    for _ in range(2):
        assert router.try_forecast(torch.ones(1, 160), 128) is None
    assert router.try_forecast(torch.ones(1, 160), 128) is not None
    assert router.snapshot()['evictions'] == 1 and ((1,), 160, 128) in router.owners


def test_dynamic_forecast_shares_owners_across_nearby_layouts(monkeypatch):
    router, built = _dynamic_router(monkeypatch, limit=4)
    # Widths in one 32-point patch bucket and horizons in one 128-step block share an owner.
    for width, horizon in ((500, 100), (490, 128), (512, 97)):
        result = router.try_forecast(torch.ones(1, width), horizon)
    assert built == [((1,), 512, 128)]
    # The replay sees NaN left padding up to the patch and returns only the requested steps.
    assert torch.isnan(result).sum() == 0 and result.shape == (1, 1, 1)
    owner = router.owners[(1,), 512, 128]
    seen = []
    owner.run = lambda context, *, prevalidated: seen.append(context.clone()) or torch.zeros(len(context), 9, 128)
    result = router.try_forecast(torch.ones(1, 500), 100)
    assert result.shape == (1, 9, 100) and result.untyped_storage().nbytes() == result.numel() * 4
    assert torch.isnan(seen[0][0, :12]).all() and torch.isfinite(seen[0][0, 12:]).all()

    # Single-row requests round up to a power of two by repeating the first history.
    context = torch.arange(3 * 64, dtype=torch.float32).reshape(3, 64)
    for _ in range(3):
        result = router.try_forecast(context, 128, request_rows=(1, 1, 1))
    assert built[-1] == ((1, 1, 1, 1), 64, 128) and result.shape[0] == 3
    # A multi-row request keeps its own layout.
    for _ in range(3):
        router.try_forecast(context, 128, request_rows=(3,))
    assert built[-1] == ((3,), 64, 128)

    # A patch-padded call replays with its unobserved left values as NaN.
    owner = router.owners[(1, 1, 1, 1), 64, 128]
    owner.run = lambda context, *, prevalidated: seen.append(context.clone()) or torch.zeros(len(context), 9, 128)
    observed = torch.ones(3, 64, dtype=torch.bool)
    observed[1, :5] = False
    router.try_forecast(context, 128, request_rows=(1, 1, 1), observed=observed)
    assert torch.isnan(seen[-1][1, :5]).all() and torch.isfinite(seen[-1][[0, 2, 3]]).all()
    torch.testing.assert_close(seen[-1][3], context[0])


def _startup(router):
    from types import SimpleNamespace

    router._capture_startup_layouts(SimpleNamespace(device=torch.device('cpu'), dtype=torch.float32))


def test_dynamic_forecast_captures_the_startup_list_before_the_first_call(monkeypatch):
    from vtsfm.adapters.timesfm25.graph_serving import DynamicFixedForecast

    router, built = _dynamic_router(monkeypatch, limit=3)
    router.warm_layouts = (((1,), 512, 128), ((1, 1), 512, 128), ((3,), 64, 256))
    _startup(router)
    assert built == [((1,), 512, 128), ((1, 1), 512, 128), ((3,), 64, 256)]
    assert all(owner.warmups == 3 for owner in router.owners.values())
    # The first request on a listed layout replays: two one-row requests, and a shorter history and horizon.
    assert router.try_forecast(torch.ones(2, 500), 100, request_rows=(1, 1)) is not None
    assert router.try_forecast(torch.ones(3, 40), 200) is not None
    snapshot = router.snapshot()
    assert (snapshot['startup_captures'], snapshot['capture_attempts'], snapshot['graph_replays']) == (3, 3, 2)
    assert list(snapshot['replays_by_layout'].items())[:2] == [('1+1x512x128', 1), ('3x64x256', 1)]
    assert snapshot['replays_by_layout']['1x512x128'] == 0 and snapshot['startup_seconds'] >= 0
    with pytest.raises(ValueError, match='exceed the graph limit 1'):
        DynamicFixedForecast(1, warm_layouts=router.warm_layouts)


def test_dynamic_forecast_startup_list_skips_low_memory_and_out_of_memory(monkeypatch):
    router, built = _dynamic_router(monkeypatch, limit=4)
    # Width 96 runs out of memory in the stub: that layout stays eager for good; the others are captured.
    router.warm_layouts = (((1,), 64, 128), ((1,), 96, 128), ((1,), 128, 128))
    _startup(router)
    assert list(router.owners) == [((1,), 64, 128), ((1,), 128, 128)] and ((1,), 96, 128) in router.failed
    assert len(router.created) == 2 and not router.free_streams
    # The list order is the LRU order: the first listed layout is evicted first.
    for width in (160, 192, 224):
        for _ in range(3):
            router.try_forecast(torch.ones(1, width), 128)
    assert ((1,), 64, 128) not in router.owners and ((1,), 128, 128) in router.owners

    low, built = _dynamic_router(monkeypatch, limit=2, free=1024**3)
    low.warm_layouts = (((1,), 64, 128),)
    _startup(low)
    snapshot = low.snapshot()
    assert not built and (snapshot['startup_captures'], snapshot['low_memory_skips'], snapshot['failed_captures']) == (0, 1, 0)


def test_dynamic_forecast_startup_failure_releases_every_owner(monkeypatch):
    router, built = _dynamic_router(monkeypatch, limit=3)
    original = router.owner_type

    def failing(runtime, example, horizon, **kwargs):
        if example.shape[1] == 128:
            raise RuntimeError('capture broke')
        return original(runtime, example, horizon, **kwargs)

    router.owner_type = failing
    router.warm_layouts = (((1,), 64, 128), ((1,), 128, 128))
    with pytest.raises(RuntimeError, match='capture broke'):
        _startup(router)
    assert not router.owners and router.runtime is None
    assert sorted(map(id, router.free_streams)) == sorted(map(id, router.created))


def test_dynamic_warm_layouts_are_checked_at_launch():
    from dataclasses import replace
    from vtsfm.adapters.timesfm25.admission import DEFAULT_LIMITS
    from vtsfm.adapters.timesfm25.graph_config import dynamic_graph_warm_layouts

    env = {'VTSFM_TIMESFM_FORECAST_MODE': 'dense-dynamic'}
    parse = lambda value, limits=DEFAULT_LIMITS, **extra: dynamic_graph_warm_layouts(
        limits, {**env, 'VTSFM_TIMESFM_FORECAST_GRAPH_WARM': value, **extra})
    assert dynamic_graph_warm_layouts(DEFAULT_LIMITS, env) == ()
    assert parse(' 1x512x128, 1+1x512x128,4x2048x256 ') == (
        ((1,), 512, 128), ((1, 1), 512, 128), ((4,), 2048, 256))
    for value, message in (('1x500x128', 'multiple of 32'), ('1x8224x128', 'at most 8192'),
                           ('1x512x100', 'multiple of 128'), ('1x512x1152', 'at most 1024'),
                           ('9+8x512x128', 'more than 16 rows'), ('1+1+1x512x128', 'groups of 1, 2, 4, 8 or 16'),
                           ('1x512', 'ROWS'), ('0x512x128', 'ROWS'), ('1+x512x128', 'ROWS'),
                           ('1x512x128,1x512x128', 'twice')):
        with pytest.raises(ValueError, match=message):
            parse(value)
    with pytest.raises(ValueError, match='more than the graph limit 1'):
        parse('1x512x128,2x512x128', VTSFM_TIMESFM_FORECAST_GRAPH_LIMIT='1')
    with pytest.raises(ValueError, match='requires VTSFM_TIMESFM_FORECAST_MODE=dense-dynamic'):
        dynamic_graph_warm_layouts(DEFAULT_LIMITS, {'VTSFM_TIMESFM_FORECAST_GRAPH_WARM': '1x512x128'})
    # Admission uses the smallest request that maps to the layout: context 2049 and horizon 129 here.
    tight = replace(DEFAULT_LIMITS, max_context=2049, max_horizon=129)
    assert parse('1x2080x256', tight) == (((1,), 2080, 256),)
    with pytest.raises(ValueError, match='admission limits'):
        parse('1x2112x256', tight)
