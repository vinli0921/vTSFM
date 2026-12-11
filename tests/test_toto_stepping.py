"""Toto's native 768-point boundary, recurrence, and request-owned cache."""

import os
from types import SimpleNamespace

import pytest

import test_toto_runtime
from test_toto_runtime import nan_padded, official, signal


checkpoint_toto = test_toto_runtime.toto


@pytest.fixture
def tiny_toto(monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('toto2')
    from vtsfm.adapters.toto2.runtime import TotoRuntime

    monkeypatch.setenv('VTSFM_FORECAST_EXECUTION', 'eager')
    monkeypatch.setenv('VTSFM_PRECISION', 'fp32')
    monkeypatch.setenv('VTSFM_TOTO_FAST_UNIT_SCALING', '0')
    monkeypatch.delenv('VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH', raising=False)
    torch.manual_seed(11)
    config = dict(patch_size=32, d_model=32, num_heads=2, num_layers=2, layer_group_size=2,
                  num_variate_layers_per_group=1, variate_layer_first=False, residual_attn_ratio=1.0)
    runtime = TotoRuntime(config)
    runtime.model.eval()
    return SimpleNamespace(runtime=runtime, reference=runtime.model, device=torch.device('cpu'), patch=32)


def _compare_block_forecast(toto, histories, horizon):
    import torch
    from vtsfm.adapters.toto2.stepping import TotoStepper

    expected = official(toto, histories, horizon)
    context = nan_padded(toto, histories)
    saved_context = context.clone()
    stepper = TotoStepper(toto.runtime)
    assert stepper.block_size == 768
    state = stepper.initialize(context, horizon, context_lengths=tuple(map(len, histories)))
    try:
        assert state.blocks_done == 0 and not stepper.complete(state)
        stepper.prefill([state])
        assert state.blocks_done == 1
        assert stepper.complete(state) == (horizon <= 768)
        if horizon > 768:
            assert state.cache_bytes > 0
            stepper.advance([state])
            assert state.blocks_done == 2 and stepper.complete(state)
        result = stepper.finalize(state)
        assert result.shape == (len(histories), 9, horizon) and result.dtype == torch.float32
        assert result.device == context.device and result.is_contiguous()
        assert result.untyped_storage().nbytes() == result.numel() * result.element_size()
        torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(context, saved_context, atol=0, rtol=0, equal_nan=True)
    finally:
        stepper.release(state)
        stepper.release(state)
    assert state.cache_bytes == state.tensor_bytes == 0


@pytest.mark.parametrize('horizon', [767, 768, 769, 1024])
def test_tiny_model_rounds_match_whole_forecast(tiny_toto, horizon):
    _compare_block_forecast(tiny_toto, [signal(79), signal(48, 2.0)], horizon)


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get('VTSFM_TEST_ADAPTER') != 'toto2',
                    reason='Set VTSFM_TEST_ADAPTER=toto2 in the pinned Toto GPU environment')
@pytest.mark.parametrize('horizon', [767, 768, 769, 1024])
def test_checkpoint_steps_match_independent_native_forecast(checkpoint_toto, horizon):
    _compare_block_forecast(checkpoint_toto, [signal(79), signal(48, 2.0)], horizon)


def test_cancelling_one_toto_cache_preserves_another(tiny_toto):
    import torch
    from vtsfm.adapters.toto2.stepping import TotoStepper

    cases = ([signal(54), signal(40)], [signal(96, 3.0)], [signal(63, -1.0)])
    stepper = TotoStepper(tiny_toto.runtime)
    cancelled, survivor = [stepper.initialize(nan_padded(tiny_toto, rows), 1024) for rows in cases[:2]]
    stepper.prefill([cancelled, survivor])
    retained_cache_bytes = survivor.cache_bytes
    assert cancelled.cache_bytes > 0 and retained_cache_bytes > 0
    stepper.release(cancelled)
    assert cancelled.cache_bytes == cancelled.tensor_bytes == 0
    assert survivor.cache_bytes == retained_cache_bytes
    joining = stepper.initialize(nan_padded(tiny_toto, cases[2]), 768)
    try:
        stepper.prefill([joining])
        stepper.advance([survivor])
        for state, rows, horizon in ((survivor, cases[1], 1024), (joining, cases[2], 768)):
            torch.testing.assert_close(stepper.finalize(state), official(tiny_toto, rows, horizon),
                                       atol=1e-4, rtol=1e-4)
    finally:
        for state in (survivor, joining):
            stepper.release(state)


def test_interleaved_toto_caches_keep_their_own_padding_masks(tiny_toto):
    import torch
    from vtsfm.adapters.toto2.stepping import TotoStepper

    # The first owner's shorter row contains fully padded patches. The second
    # owner's rows have different widths and no fully padded patch.
    histories = ([signal(97), signal(32, 2.)], [signal(191, 3.), signal(161, -1.)])
    expected = [official(tiny_toto, rows, 1024) for rows in histories]
    stepper = TotoStepper(tiny_toto.runtime)
    states = [stepper.initialize(nan_padded(tiny_toto, rows), 1024) for rows in histories]
    try:
        stepper.prefill(states)
        stepper.advance(states)
        for state, reference in zip(states, expected, strict=True):
            torch.testing.assert_close(stepper.finalize(state), reference, atol=1e-4, rtol=1e-4)
    finally:
        for state in states:
            stepper.release(state)


@pytest.mark.parametrize('lengths', [(4,), (4, 0), (4, 5), (4, True)])
def test_supplied_lengths_validate_bounds(tiny_toto, lengths):
    import torch
    from vtsfm.adapters.toto2.stepping import TotoStepper

    stepper = TotoStepper(tiny_toto.runtime)
    x = torch.zeros(2, 4, device=tiny_toto.device)
    with pytest.raises(ValueError, match='Toto block lengths'):
        stepper.initialize(x, 769, context_lengths=lengths)


def test_toto_stepper_rejects_invalid_block_graph_flag(tiny_toto, monkeypatch):
    from vtsfm.adapters.toto2.stepping import TotoStepper

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH', 'true')
    with pytest.raises(ValueError, match='VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH must be 0 or 1'):
        TotoStepper(tiny_toto.runtime)


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get('VTSFM_TEST_ADAPTER') != 'toto2',
                    reason='Set VTSFM_TEST_ADAPTER=toto2 in the pinned Toto GPU environment')
@pytest.mark.skipif(os.environ.get('VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH') != '1',
                    reason='Opt in to the experimental Toto block graph')
def test_toto_block_graph_keeps_interleaved_request_caches_and_native_parity(checkpoint_toto, monkeypatch):
    import torch
    from vtsfm.adapters.toto2 import fast_scaling
    from vtsfm.adapters.toto2.stepping import TotoStepper

    toto = checkpoint_toto
    # Isolate the graph's stride-aware mode from the other checkpoint tests.
    monkeypatch.setenv('VTSFM_TOTO_FAST_UNIT_SCALING', 'stride-aware')
    monkeypatch.setattr(toto.runtime, 'fast_unit_scaling', True)
    monkeypatch.setattr(toto.runtime, 'unit_scaling_mode', 'stride-aware')
    fast_scaling.install()
    stepper = TotoStepper(toto.runtime)
    histories = ([signal(512), signal(512, 2.)], [signal(512, 3.), signal(512, -1.)])
    expected = [official(toto, rows, 1024) for rows in histories]
    assert not torch.equal(*expected)
    states = [
        stepper.initialize(nan_padded(toto, rows), 1024, context_lengths=(512, 512))
        for rows in histories
    ]
    try:
        stepper.prefill(states)
        assert all(state.blocks_done == 1 and state.cache_bytes > 0 for state in states)
        first_keys = {s.decode.cache.cache_layers[0].keys.untyped_storage().data_ptr() for s in states}
        assert len(first_keys) == len(states)

        # Advance in reverse order so the most recently staged input is not
        # the only one whose continuation sees the correct KV prefix.
        stepper.advance(states[::-1])
        assert all(state.blocks_done == 2 and state.cache_bytes == 0 for state in states)
        for state, target in zip(states, expected, strict=True):
            torch.testing.assert_close(stepper.finalize(state), target, atol=1e-4, rtol=1e-4)
        stats = stepper.graph_snapshot()
        assert stats['prefill_replays'] == stats['continuation_replays'] == len(states)
    finally:
        for state in states:
            stepper.release(state)
        stepper.close()
        stepper.close()
    assert stepper.block_graph is None
    assert all(state.tensor_bytes == 0 for state in states)
