"""Route actual CPU tensors to a fake fixed forecast owner, without CUDA or weights."""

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
