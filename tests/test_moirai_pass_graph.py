"""Moirai pass graphs on CPU: pass keys, capture policy, limits and failed captures, without CUDA."""
import pytest


@pytest.fixture
def passes(monkeypatch):
    """Return (build, captured, free, module): an owner factory, the captured pass shapes and free memory."""
    torch = pytest.importorskip('torch')
    pytest.importorskip('uni2ts')
    from vtsfm.adapters.moirai2 import pass_graph as module
    from vtsfm.adapters.moirai2.runtime import MoiraiRuntime

    monkeypatch.setenv('VTSFM_FORECAST_EXECUTION', 'eager')
    monkeypatch.setenv('VTSFM_PRECISION', 'fp32')
    monkeypatch.setenv('VTSFM_MOIRAI_ATTENTION', 'upstream')
    torch.manual_seed(5)
    runtime = MoiraiRuntime(dict(d_model=64, d_ff=128, num_layers=1, patch_size=16,
        num_predict_token=4, max_seq_len=128, attn_dropout_p=0.0, dropout_p=0.0, scaling=True))
    runtime.model.eval()
    captured, free = [], [1 << 40]
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free[0], free[0]))

    class Capture:
        """Run the pass eagerly on replay; record what was captured."""

        def __init__(self, model, inputs, pool, abandoned):
            self.model = model
            captured.append(tuple(inputs[0].shape))

        def replay(self, inputs):
            return self.model(*inputs, training_mode=False)

        def close(self):
            pass

    def build(**options):
        owner = module.MoiraiPassGraph(capture_type=Capture, **options)
        # warm() requires CUDA; a CPU owner runs on the caller's stream.
        owner.runtime, owner.device = runtime, torch.device('cpu')
        owner.setup = {'seconds': 0.0, 'capture_seconds': 0.0}
        return owner

    return build, captured, free, module


def _forecast(owner, context, horizon):
    import torch

    with torch.inference_mode():
        return owner.try_forecast(context, [context.shape[1]] * context.shape[0], horizon)


def _native(owner, context, horizon):
    import torch

    with torch.inference_mode():
        return owner.runtime.forecast(context, horizon)


def test_splits_of_one_total_share_pass_graphs_and_match_native(passes):
    import torch

    build, captured, _, _ = passes
    owner = build()
    first = torch.sin(torch.arange(160.0) / 7)[None]
    # 10 context and 16 prediction patches, then 12 and 14: the same 26-patch total.
    out = _forecast(owner, first, 256)
    assert torch.equal(out, _native(owner, first, 256))
    # Four passes: the first (one trajectory) stays eager, the second is captured, the others replay.
    assert len(captured) == 1 and captured[0][1] == 9
    snapshot = owner.snapshot()
    assert (snapshot['calls'], snapshot['graph_replays'], snapshot['forecasts']) == (4, 3, 1)
    second = torch.cos(torch.arange(190.0) / 5)[None]
    out = _forecast(owner, second, 220)
    assert torch.equal(out, _native(owner, second, 220))
    assert len(captured) == 1
    snapshot = owner.snapshot()
    assert (snapshot['calls'], snapshot['graph_replays'], snapshot['resident_graphs']) == (8, 6, 1)


def test_short_forecasts_capture_a_pass_on_its_third_use(passes):
    import torch

    build, captured, _, _ = passes
    owner = build()
    context = torch.sin(torch.arange(100.0) / 3)[None]
    for call in range(3):
        out = _forecast(owner, context, 96)
        assert torch.equal(out, _native(owner, context, 96))
        # Two passes per forecast: nothing repeats within one, so both are captured on the third forecast.
        assert len(captured) == (2 if call == 2 else 0)
    assert owner.snapshot()['graph_replays'] == 2


def test_failed_capture_is_kept_until_every_graph_closes(passes, monkeypatch):
    import contextlib

    import torch

    class Graph:
        def capture_begin(self, pool):
            pass

        def capture_end(self):
            pass

    def model(*inputs, training_mode):
        raise torch.OutOfMemoryError('capture')

    monkeypatch.setattr(torch.cuda, 'CUDAGraph', Graph)
    module = passes[3]
    monkeypatch.setattr(module, 'fixed_attention', lambda model, inputs: contextlib.nullcontext())
    abandoned = []
    with pytest.raises(torch.OutOfMemoryError):
        module._PassCapture(model, (torch.zeros(1, 5),), None, abandoned)
    assert len(abandoned) == 1 and isinstance(abandoned[0], Graph)


def test_out_of_memory_capture_keeps_the_pass_eager(passes):
    import torch

    build, captured, _, _ = passes
    owner = build()

    def failing(model, inputs, pool, abandoned):
        captured.append(tuple(inputs[0].shape))
        raise torch.OutOfMemoryError('capture')

    owner.capture_type = failing
    context = torch.sin(torch.arange(160.0) / 7)[None]
    for _ in range(2):
        assert torch.equal(_forecast(owner, context, 256), _native(owner, context, 256))
    # The failed pass is never tried again; the one-trajectory pass is captured on its own third use only.
    snapshot = owner.snapshot()
    assert len(captured) == 1 and snapshot['failed_captures'] == 1 and snapshot['graph_replays'] == 0


def test_graph_limit_memory_and_padding_keep_passes_eager(passes):
    import torch

    build, captured, free, module = passes
    owner = build(limit=1)
    a = torch.sin(torch.arange(160.0) / 7)[None]
    b = torch.sin(torch.arange(400.0) / 9)[None]
    assert torch.equal(_forecast(owner, a, 256), _native(owner, a, 256))
    assert torch.equal(_forecast(owner, b, 256), _native(owner, b, 256))
    assert len(captured) == 1 and owner.snapshot()['resident_graphs'] == 1

    owner = build()
    free[0] = module.DYNAMIC_GRAPH_FREE_BYTES - 1
    assert torch.equal(_forecast(owner, a, 256), _native(owner, a, 256))
    # Each later pass retries, and none is captured below the free-memory floor.
    assert owner.snapshot()['low_memory_skips'] == 3 and owner.snapshot()['resident_graphs'] == 0

    rows = torch.stack([torch.sin(torch.arange(64.0)), torch.cos(torch.arange(64.0))])
    with torch.inference_mode():
        assert owner.try_forecast(rows, [64, 48], 96) is None
    assert owner.snapshot()['fallback_rows'] == 2
