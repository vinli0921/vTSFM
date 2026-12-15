"""Native Moirai quantile recursion, batch routing and request-state lifetime."""
import gc
import os
import weakref

import pytest


@pytest.fixture
def model(monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('uni2ts')
    from vtsfm.adapters.moirai2.runtime import MoiraiRuntime

    monkeypatch.setenv('VTSFM_FORECAST_EXECUTION', 'eager')
    monkeypatch.setenv('VTSFM_PRECISION', 'fp32')
    monkeypatch.setenv('VTSFM_MOIRAI_ATTENTION', 'upstream')
    torch.manual_seed(21)
    runtime = MoiraiRuntime(dict(d_model=64, d_ff=128, num_layers=1, patch_size=16,
        num_predict_token=4, max_seq_len=128, attn_dropout_p=0.0, dropout_p=0.0, scaling=True))
    device = 'cuda' if os.environ.get('VTSFM_TEST_ADAPTER') == 'moirai2' else 'cpu'
    runtime.model.to(device).eval()
    return runtime


@pytest.mark.parametrize('horizon', [1, 64, 65, 96, 129, 1024])
def test_repeated_rounds_match_native(model, horizon):
    import torch
    from vtsfm.adapters.moirai2.stepping import MoiraiStepper

    device = next(model.model.parameters()).device
    history = torch.sin(torch.arange(134, device=device).reshape(2, 67) / 8)
    history[0, :14] = float('nan')
    expected = torch.cat([model.forecast(history[:1,14:], horizon), model.forecast(history[1:], horizon)])
    stepper = MoiraiStepper(model)
    state = stepper.initialize(history, horizon)
    assert state.blocks_done == 0
    stepper.prefill([state])
    while not stepper.complete(state):
        stepper.advance([state])
    assert state.blocks_done == (horizon + 63) // 64
    out = stepper.finalize(state)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
    assert out.untyped_storage().nbytes() == out.numel() * out.element_size()
    stepper.release(state)
    stepper.release(state)
    assert state.tensor_bytes == state.cache_bytes == 0


def test_shared_round_survives_peer_release_and_new_arrival(model):
    import torch
    from vtsfm.adapters.moirai2.stepping import MoiraiStepper

    device = next(model.model.parameters()).device
    x = torch.randn(3, 48, device=device)
    x[0, :5] = float('nan')
    y = torch.randn(1, 48, device=device) + 3
    expected, new_expected = model.forecast(x[1:], 143), model.forecast(y, 63)
    stepper = MoiraiStepper(model)
    cancelled, survivor = stepper.initialize(x[:1], 143), stepper.initialize(x[1:], 143)
    stepper.prefill([cancelled, survivor])
    stepper.advance([survivor, cancelled])
    ref = weakref.ref(cancelled.groups[0].inputs[0])
    enabled = gc.isenabled()
    try:
        gc.disable()
        stepper.release(cancelled)
        assert ref() is None
    finally:
        if enabled:
            gc.enable()
    joining = stepper.initialize(y, 63)
    stepper.prefill([joining])
    stepper.advance([survivor])
    torch.testing.assert_close(stepper.finalize(survivor), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(stepper.finalize(joining), new_expected, atol=1e-4, rtol=1e-4)
    for state in [joining, survivor]:
        stepper.release(state)


@pytest.mark.skipif(not os.environ.get('VTSFM_MOIRAI_BLOCK_CHECKPOINT'),
                    reason='Set VTSFM_MOIRAI_BLOCK_CHECKPOINT=cpu or cuda in the pinned model environment')
@pytest.mark.parametrize('horizon', [147, 1024])
def test_real_checkpoint_scheduled_recursion_against_independent_native(horizon, monkeypatch):
    """An actual weight-parity check that can run with CUDA hidden as a separate CPU control."""
    import json
    from pathlib import Path

    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    from vtsfm.adapters.moirai2.runtime import MoiraiRuntime
    from vtsfm.adapters.moirai2.spec import MODEL_ID, MODEL_REVISION
    from vtsfm.adapters.moirai2.stepping import MoiraiStepper

    monkeypatch.setenv('VTSFM_CONTINUOUS_BATCHING', '1')
    device = os.environ['VTSFM_MOIRAI_BLOCK_CHECKPOINT']
    assert device in ('cpu', 'cuda')
    snap = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                                  allow_patterns=['config.json', 'model.safetensors']))
    model = MoiraiRuntime(json.loads((snap/'config.json').read_text()))
    model.model.load_state_dict(load_file(str(snap/'model.safetensors')), strict=True)
    model.model.to(device).eval()
    stepper = MoiraiStepper(model)
    ref_model = Moirai2Module.from_pretrained(snap).to(device).eval()
    if horizon == 1024:
        # This specific unequal-length forecast failed at Q0.1/step 688 on A100
        # when independently submitted rows were merged/padded into one larger call.
        from test_timesfm_http_batching import _case
        requests = [_case('peer',(79,81),-1.,horizon), _case('other',(81,),1.,horizon)]
        batches = [[torch.tensor(row['target']) for row in req['inputs']] for req in requests]
    else:
        batches = [[torch.sin(torch.arange(61)/17)], [torch.cos(torch.arange(63)/13)]]
    with torch.inference_mode():
        states = []
        for batch in batches:
            lengths = tuple(len(x) for x in batch)
            context = torch.full((len(batch),max(lengths)),float('nan'),device=device)
            for row,x in zip(context,batch,strict=True):
                row[-len(x):] = x
            states.append(stepper.initialize(context,horizon,context_lengths=lengths))
        stepper.prefill(states)
        while not all(stepper.complete(s) for s in states):
            stepper.advance(states)
        for batch, state in zip(batches, states, strict=True):
            actual = stepper.finalize(state)
            for row,x in zip(actual,batch,strict=True):
                reference = Moirai2Forecast(module=ref_model, context_length=len(x), prediction_length=horizon,
                    target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).to(device).eval()
                official = torch.from_numpy(reference.predict([x.numpy()])).to(device)
                torch.testing.assert_close(row, official[0], atol=1e-4, rtol=1e-4)
            stepper.release(state)


def test_supplied_lengths_validate_padding_and_observations(model):
    import torch
    from vtsfm.adapters.moirai2.stepping import MoiraiStepper

    stepper = MoiraiStepper(model)
    x = torch.zeros(2, 4, device=next(model.model.parameters()).device)
    x[1, 1] = torch.nan
    with pytest.raises(ValueError, match='padding'):
        stepper.initialize(x, 65, context_lengths=(4, 4))
    x[1, 1] = 1
    with pytest.raises(ValueError, match='padding'):
        stepper.initialize(x, 65, context_lengths=(4, 3))
    x[1, 0] = torch.nan
    stepper.release(stepper.initialize(x, 65, context_lengths=(4, 3)))


@pytest.mark.skipif(os.environ.get('VTSFM_TEST_ADAPTER') != 'moirai2',
                    reason='Opt in to the pinned Linux/CUDA Moirai environment')
def test_recursive_graph_reuses_buffers_across_native_geometry_owners(model, monkeypatch):
    import torch
    from vtsfm.adapters.moirai2.stepping import BLOCK_GRAPH_ENV, MoiraiStepper

    monkeypatch.setenv(BLOCK_GRAPH_ENV, '1')
    device = next(model.model.parameters()).device
    history = torch.arange(1024, device=device).reshape(2, 512)
    inputs = (torch.sin(history / 17), torch.cos(history / 23) + 3, torch.sin(history[:1] / 31))
    expected = [model.forecast(rows, 1024) for rows in inputs]
    stepper = MoiraiStepper(model)
    states = [stepper.initialize(rows, 1024, context_lengths=(512,) * rows.shape[0]) for rows in inputs]
    try:
        stepper.prefill(states)
        for _ in range(15):
            stepper.advance(states)
        assert stepper.block_graph.replays == 30
        for state, reference in zip(states, expected, strict=True):
            torch.testing.assert_close(stepper.finalize(state), reference, atol=1e-4, rtol=1e-4)
    finally:
        for state in states:
            stepper.release(state)
        stepper.close()
        stepper.close()
    assert stepper.block_graph is None
    assert all(state.tensor_bytes == 0 for state in states)
