"""Manual A100 checks for the opt-in TimesFM eager patch statistics."""
# ruff: noqa: F811

import os

import pytest

from test_timesfm_native_kv import _context, device_monitor, runtimes  # noqa: F401


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.environ.get('VTSFM_RUN_TIMESFM_EAGER_PATCH_STATS') != '1',
        reason='Set VTSFM_RUN_TIMESFM_EAGER_PATCH_STATS=1 on an idle A100',
    ),
]


@pytest.fixture
def patch_calls(runtimes, monkeypatch):
    from vtsfm.adapters.timesfm25 import patch_statistics

    reference, candidate = runtimes
    monkeypatch.setattr(reference, 'eager_patch_statistics', False)
    monkeypatch.setattr(candidate, 'eager_patch_statistics', True)
    fused = patch_statistics.fused_patch_statistics
    calls = []

    def record(inputs, masks, **kwargs):
        calls.append(tuple(inputs.shape))
        return fused(inputs, masks, **kwargs)

    monkeypatch.setattr(patch_statistics, 'fused_patch_statistics', record)
    return calls


@pytest.mark.parametrize('rows,patches', [(2, 64), (4, 64), (6, 64), (8, 64), (32, 224)])
def test_fused_patch_statistics_match_upstream_bits(rows, patches, device_monitor):
    import torch
    from timesfm.torch.util import revin, update_running_stats

    from vtsfm.adapters.timesfm25.patch_statistics import fused_patch_statistics

    time = torch.arange(patches * 32, device='cuda', dtype=torch.float32) / 100
    histories = torch.stack([torch.sin(time * (i + 1)) + i for i in range(rows // 2)])
    histories[0] = 0.125 + torch.sin(time) * 1e-4
    masks = torch.zeros_like(histories, dtype=torch.bool)
    masks[:, :32] = True
    masks[:, 97::7] = True
    masks[:, 128:160] = True
    if rows > 2:
        masks[1] = True
    values = histories.masked_fill(masks, 0)
    normalized = revin(values, values.mean(-1, keepdim=True), values.std(-1, keepdim=True))
    packed = torch.cat((normalized, -normalized)).reshape(rows, patches, 32)
    padding = masks.repeat(2, 1).reshape_as(packed)

    state = tuple(torch.zeros(rows, device='cuda', dtype=torch.float32) for _ in range(3))
    means, stds = [], []
    for index in range(patches):
        state, _ = update_running_stats(*state, packed[:, index], padding[:, index])
        means.append(state[1])
        stds.append(state[2])
    expected = (torch.stack(means, dim=1), torch.stack(stds, dim=1), state[0])
    actual = fused_patch_statistics(packed, padding, return_final_count=True)
    for value, native in zip(actual, expected, strict=True):
        torch.testing.assert_close(value.view(torch.int32), native.view(torch.int32), rtol=0, atol=0)


@pytest.mark.parametrize('masked', [False, True])
@pytest.mark.parametrize('rows,width,horizon,used_fused', [
    (1, 2048, 96, True),
    (2, 2048, 96, True),
    (3, 2048, 96, True),
    (4, 2048, 96, True),
    (16, 7168, 96, True),
    (1, 2048, 95, False),
    (1, 2048, 129, False),
    (5, 2048, 96, False),
    (1, 512, 96, False),
])
def test_opt_in_whole_forecast_preserves_parity_and_fallback(
        runtimes, patch_calls, rows, width, horizon, used_fused, masked):
    import torch

    reference, candidate = runtimes
    context = _context((width,) * rows)
    if masked:
        # Left padding across a patch requires independent native decodes.
        context[0, :49] = torch.nan
    expected = reference.forecast(context, horizon)
    assert not patch_calls
    actual = candidate.forecast(context, horizon)
    assert patch_calls == ([(rows * 2, width // 32, 32)] if used_fused and not masked else [])
    assert actual.device == context.device and actual.shape == (rows, 9, horizon)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_prepared_requests_keep_routing_and_quantile_order(runtimes, patch_calls):
    import torch

    from vtsfm.adapters.timesfm25.spec import TIMESFM25
    from vtsfm.batching import BatchKey, BatchRequest, plan_batches
    from vtsfm.execution import PreparedBatch, PreparedRequest

    reference, candidate = runtimes
    width, horizon = 2048, 96
    context = _context((width,) * 4)
    levels = (0.2, 0.8)
    capabilities = TIMESFM25.execution_capabilities
    key = BatchKey(TIMESFM25.name, TIMESFM25.model_id, TIMESFM25.model_revision,
                   width, horizon, levels, execution_options=capabilities.execution_options)
    requests = []
    for name, histories in (('one', context[:1]), ('three', context[1:])):
        rows = histories.shape[0]
        requests.append(PreparedRequest(
            BatchRequest(name, key, (1,) * rows),
            histories, (width,) * rows, torch.ones_like(histories, dtype=torch.bool),
            tuple(f'{name}-{index}' for index in range(rows)), capabilities,
        ))

    plan, = plan_batches([request.metadata for request in requests], max_rows=4, max_requests=2)
    batch = PreparedBatch(plan, tuple(requests))
    stock = reference.execute(batch).split()
    assert not patch_calls
    result = candidate.execute(batch).split()
    assert patch_calls == [(8, 64, 32)]
    assert tuple(result) == ('one', 'three')
    for request in requests:
        name = request.metadata.request_id
        forecast = result[name]
        assert forecast.item_ids == request.item_ids
        assert forecast.quantile_levels == levels
        torch.testing.assert_close(forecast.values, stock[name].values, rtol=1e-4, atol=1e-4)
