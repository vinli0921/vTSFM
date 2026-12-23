"""One stacked normal+flipped decode matches the original two-call flip invariance."""

from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('timesfm')

from test_timesfm_block_decode import tiny_model  # noqa: E402
from timesfm.torch.util import revin  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from vtsfm.adapters.timesfm25 import runtime as timesfm_runtime  # noqa: E402
from vtsfm.adapters.timesfm25.graph_config import CHILLER_GRAPH_SHAPE, FUSED_GRAPH_SHAPE  # noqa: E402
from vtsfm.adapters.timesfm25.graph_serving import ServingFixedForecast  # noqa: E402
from vtsfm.adapters.timesfm25.runtime import TimesFMRuntime  # noqa: E402
from vtsfm.adapters.timesfm25.spec import FLIP_LAYOUT_ENV, TIMESFM25  # noqa: E402
from vtsfm.adapters.timesfm25.stepping import TimesFMStepper  # noqa: E402
from vtsfm.batching import BatchKey, BatchRequest, plan_batches  # noqa: E402
from vtsfm.execution import PreparedBatch, PreparedRequest  # noqa: E402


@pytest.fixture(params=[True, False], ids=['fused-qkv', 'separate-qkv'])
def runtime(request):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    actual = object.__new__(TimesFMRuntime)
    actual.model = tiny_model(request.param)
    actual.flip_layout = 'split-linear'
    actual.precision = 'fp32'
    try:
        yield actual
    finally:
        torch.set_num_threads(threads)


def context(lengths, offset=0.0):
    values = torch.full((len(lengths), max(lengths)), float('nan'))
    for row, width in enumerate(lengths):
        time = torch.arange(width, dtype=torch.float32)
        values[row, -width:] = torch.sin(time / (5 + row)) * (row + 1) + offset
    return values


def two_call_forecast(model, context, horizon):
    """The pre-#52 runtime: one native decode for x and a second one for -x."""
    observed = torch.isfinite(context)
    left = -context.shape[-1] % model.p
    values = F.pad(context.masked_fill(~observed, 0), (left, 0))
    padding = F.pad(~observed, (left, 0), value=True)
    positive = (values >= 0).all(dim=-1, keepdim=True).unsqueeze(-1)
    mean, std = values.mean(dim=-1, keepdim=True), values.std(dim=-1, keepdim=True)
    normalized = revin(values, mean, std, reverse=False)

    def decode(inputs):
        prefill, spread, autoregressive = model.decode(horizon, inputs, padding)
        blocks = [prefill[:, -1]] + ([autoregressive.flatten(1, 2)] if autoregressive is not None else [])
        return torch.cat(blocks, dim=1)[:, :horizon, 1:], spread[:, :horizon, 1:]

    forecast, spread = decode(normalized)
    flipped_forecast, flipped_spread = decode(-normalized)
    forecast = (forecast - flipped_forecast.flip(-1)) / 2
    spread = (spread - flipped_spread.flip(-1)) / 2
    median = forecast[..., 4:5]
    continuous = spread - spread[..., 4:5] + median
    lower = torch.cat((median, continuous[..., :4].flip(-1)), dim=-1).cummin(dim=-1).values[..., 1:].flip(-1)
    upper = torch.cat((median, continuous[..., 5:]), dim=-1).cummax(dim=-1).values[..., 1:]
    quantiles = revin(torch.cat((lower, median, upper), dim=-1), mean, std, reverse=True)
    return torch.where(positive, quantiles.clamp_min(0), quantiles).transpose(1, 2)


CASES = [((40,), 1, 0.0), ((17, 32, 33), 128, -0.5), ((64, 97), 129, 3.0), ((160, 31), 513, 0.2)]


@pytest.mark.parametrize('lengths,horizon,offset', CASES)
def test_whole_forecast_decodes_both_flips_in_one_call(runtime, monkeypatch, lengths, horizon, offset):
    monkeypatch.setattr(timesfm_runtime, '_supports_split_linear', lambda *_: True)
    values = context(lengths, offset)
    original = values.clone()
    with torch.inference_mode():
        expected = two_call_forecast(runtime.model, values, horizon)
    decode, calls = runtime.model.decode, []

    def counted(horizon, inputs, masks):
        calls.append(inputs.shape[0])
        # Stream-major: the second half is exactly the negated first half.
        torch.testing.assert_close(inputs[len(lengths):], -inputs[:len(lengths)], rtol=0, atol=0)
        assert torch.equal(masks[len(lengths):], masks[:len(lengths)])
        return decode(horizon, inputs, masks)

    monkeypatch.setattr(runtime.model, 'decode', counted)
    actual = runtime.forecast(values, horizon)
    assert calls == [2 * len(lengths)]
    assert actual.shape == (len(lengths), 9, horizon)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(values, original, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('lengths,horizon,offset', CASES)
@pytest.mark.parametrize('source', ['runtime-layout', 'graph-fallback'])
def test_split_layout_keeps_native_flip_batch_geometry(runtime, monkeypatch, lengths, horizon, offset, source):
    values = context(lengths, offset)
    original = values.clone()
    with torch.inference_mode():
        expected = two_call_forecast(runtime.model, values, horizon)
    if source == 'graph-fallback':
        runtime.fixed_forecast = SimpleNamespace(try_forecast=lambda *_: None)
    else:
        runtime.flip_layout = 'split'
    decode, calls = runtime.model.decode, []

    def counted(horizon, inputs, masks):
        calls.append((inputs.clone(), masks.clone()))
        return decode(horizon, inputs, masks)

    monkeypatch.setattr(runtime.model, 'decode', counted)
    actual = runtime.forecast(values, horizon)
    assert len(calls) == 2
    assert calls[0][0].shape[0] == calls[1][0].shape[0] == len(lengths)
    torch.testing.assert_close(calls[0][0], -calls[1][0], rtol=0, atol=0)
    assert torch.equal(calls[0][1], calls[1][1])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(values, original, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('rows,width,horizon', [
    (1, 2048, 96), (1, 128, 256), (2, 512, 1024), (4, 512, 96), (16, 7168, 96),
])
def test_split_linear_requires_qualified_inputs(monkeypatch, rows, width, horizon):
    supports = timesfm_runtime._supports_split_linear
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: device)
    inputs = SimpleNamespace(shape=torch.Size((rows, width)), device=(8, 0), is_cuda=True, dtype=torch.float32)
    observed = torch.ones(inputs.shape, dtype=torch.bool)
    assert supports(inputs, observed, horizon)
    assert not supports(inputs, observed, horizon - 1)
    for change in (dict(shape=(rows, width - 1)), dict(shape=(17, width)), dict(device=(8, 6)),
                   dict(is_cuda=False), dict(dtype=torch.bfloat16)):
        assert not supports(SimpleNamespace(**(vars(inputs) | change)), observed, horizon)
    observed[0, 0] = False
    assert not supports(inputs, observed, horizon)


def test_fusion_checks_each_request_geometry_before_packing(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (8, 0))
    context = SimpleNamespace(shape=(3, 512), device='cuda', is_cuda=True, dtype=torch.float32)
    # B3/H256 is unqualified as one request. B1 + B2 is qualified.
    assert timesfm_runtime._supports_split_linear(context, None, 256, (1, 2))
    assert not timesfm_runtime._supports_split_linear(context, None, 256, (3,))


@pytest.mark.parametrize('rows,width,horizon,expected', [
    (1, 128, 96, [1, 1]), (2, 512, 256, [4, 2, 2]), (3, 128, 96, [3, 3]), (4, 128, 96, [8]),
])
def test_split_linear_keeps_native_norm_size_on_small_blocks(runtime, monkeypatch, rows, width, horizon, expected):
    norm = runtime.model.stacked_xf[0].post_attn_ln
    forward, calls = norm.forward, []

    def record(inputs):
        calls.append(inputs.shape[0])
        return forward(inputs)

    monkeypatch.setattr(norm, 'forward', record)
    runtime.flip_layout = 'split-linear'
    runtime._split_linear_rows = timesfm_runtime.install_split_linear(runtime.model)
    monkeypatch.setattr(timesfm_runtime, '_supports_split_linear', lambda *_: True)
    runtime.forecast(context((width,) * rows), horizon)
    assert calls == expected


def test_default_limits_projection_splitting_to_active_decode(runtime, monkeypatch):
    monkeypatch.delenv(FLIP_LAYOUT_ENV, raising=False)
    original_keys = tuple(runtime.model.state_dict())
    model = runtime.model
    monkeypatch.setattr(timesfm_runtime.timesfm, 'TimesFM_2p5_200M_torch',
                        lambda **kwargs: SimpleNamespace(model=model))
    runtime = TimesFMRuntime({})
    assert tuple(runtime.model.state_dict()) == original_keys
    first_linear = next(module for module in runtime.model.modules() if isinstance(module, torch.nn.Linear))
    other_model = torch.nn.Sequential(torch.nn.Linear(3, 4))
    timesfm_runtime.install_split_linear(other_model)

    decode, linear = runtime.model.decode, F.linear
    calls, projection_calls, other_calls = [], [], []

    def record_linear(inputs, weight, bias):
        if weight is first_linear.weight:
            projection_calls.append(inputs.shape[0])
        if weight is other_model[0].weight:
            other_calls.append(inputs.shape[0])
        return linear(inputs, weight, bias)

    def record_decode(horizon, inputs, masks):
        calls.append(inputs.shape[0])
        other_model(torch.zeros(10, 3))
        return decode(horizon, inputs, masks)

    monkeypatch.setattr(F, 'linear', record_linear)
    monkeypatch.setattr(runtime.model, 'decode', record_decode)
    # Exercise routing and projection shapes on CPU without simulating CUDA.
    monkeypatch.setattr(timesfm_runtime, '_supports_split_linear',
                        lambda _context, observed, _horizon, _rows: bool(observed.all()))
    runtime.forecast(context((64,) * 5), 96)
    assert calls == [10]
    assert projection_calls == [5, 5]
    assert other_calls == [10]

    calls.clear()
    projection_calls.clear()
    runtime.forecast(context((63, 64, 64, 64, 64)), 96)
    assert calls == [5, 5]
    assert projection_calls == [5, 5]
    assert not runtime._split_linear_rows.get()


@pytest.fixture
def fused_batch():
    xs = [context((128,)), context((128, 128), 2.0)]
    cap = TIMESFM25.execution_capabilities
    key = BatchKey(TIMESFM25.name, TIMESFM25.model_id, TIMESFM25.model_revision, 128, 256,
                   (0.1, 0.5, 0.9), execution_options=cap.execution_options)
    reqs = tuple(PreparedRequest(BatchRequest(str(i), key, (1,) * len(x)), x, (128,) * len(x),
                                 torch.isfinite(x), tuple(f'{i}-{j}' for j in range(len(x))), cap)
                 for i, x in enumerate(xs))
    plan, = plan_batches([r.metadata for r in reqs], max_rows=3, max_requests=2)
    return PreparedBatch(plan, reqs)


def test_bf16_rejects_fusion_in_direct_execution(runtime, fused_batch):
    runtime.precision = 'bf16'
    with pytest.raises(ValueError, match='BF16 requires one independent forecast'):
        runtime.execute(fused_batch)


def test_fusion_preserves_request_boundaries_and_resets_after_error(runtime, monkeypatch, fused_batch):
    monkeypatch.setattr(timesfm_runtime, '_supports_split_linear', lambda *_: True)
    layer = next(m for m in runtime.model.tokenizer.modules() if isinstance(m, torch.nn.Linear))
    linear, calls = F.linear, []

    def trace(inputs, weight, bias=None):
        if weight is layer.weight:
            calls.append(inputs.shape[0])
        return linear(inputs, weight, bias)

    monkeypatch.setattr(F, 'linear', trace)
    results = runtime.execute(fused_batch).split()
    assert calls == [1, 2, 1, 2] * 2
    with torch.inference_mode():
        for i, request in enumerate(fused_batch.requests):
            ref = two_call_forecast(runtime.model, request.context, 256)[:, [0, 4, 8]]
            torch.testing.assert_close(results[str(i)].values, ref, rtol=1e-5, atol=1e-5)
    with pytest.raises(RuntimeError, match='cancel'):
        with runtime.split_linear((1, 2)):
            raise RuntimeError('cancel')
    assert not runtime._split_linear_rows.get()


@pytest.mark.parametrize('shape', [CHILLER_GRAPH_SHAPE, FUSED_GRAPH_SHAPE])
def test_prepared_batch_fallback_uses_native_size_for_unknown_shapes(runtime, monkeypatch, shape):
    values, horizon = context((64, 64), -0.5), 33
    capabilities = TIMESFM25.execution_capabilities
    key = BatchKey(TIMESFM25.name, TIMESFM25.model_id, TIMESFM25.model_revision, 64, horizon,
                   (0.1, 0.5, 0.9), execution_options=capabilities.execution_options)
    metadata = BatchRequest('fallback', key, (1, 1))
    request = PreparedRequest(metadata, values, (64, 64), torch.isfinite(values), ('a', 'b'), capabilities)
    plan, = plan_batches([metadata], max_rows=2, max_requests=1)
    batch = PreparedBatch(plan, (request,))
    runtime.fixed_forecast = ServingFixedForecast('dense-graph', shape)
    expected = runtime.forecast(values, horizon)[:, [0, 4, 8]]
    decode, decode_rows = runtime.model.decode, []

    def counted(horizon, inputs, masks):
        decode_rows.append(inputs.shape[0])
        return decode(horizon, inputs, masks)

    monkeypatch.setattr(runtime.model, 'decode', counted)
    actual = runtime.execute(batch).values
    assert decode_rows == [2, 2]
    assert runtime.fixed_forecast.fallbacks == 2
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('lengths,horizon,offset', CASES)
def test_block_mode_matches_the_two_call_forecast(runtime, lengths, horizon, offset):
    values = context(lengths, offset)
    with torch.inference_mode():
        expected = two_call_forecast(runtime.model, values, horizon)
    stepper = TimesFMStepper(runtime)
    state = stepper.initialize(values, horizon)
    stepper.prefill([state])
    while not stepper.complete(state):
        stepper.advance([state])
    torch.testing.assert_close(stepper.finalize(state), expected, rtol=1e-5, atol=1e-5)
    stepper.release(state)
    assert state.tensor_bytes == 0


def test_shared_prefill_cohort_gives_each_request_its_own_cache_copies(runtime):
    stepper = TimesFMStepper(runtime)
    values = [context((33, 64), -0.3), context((64,), 1.0)]
    states = [stepper.initialize(value, 257) for value in values]
    stepper.prefill(states)
    # Layers can share a packed allocation within one request and sign.
    seen = set()
    for state in states:
        for stream in state.passes:
            tensors = [tensor for cache in stream.caches for tensor in (cache.key, cache.value)]
            storages = {tensor.untyped_storage().data_ptr() for tensor in tensors}
            assert seen.isdisjoint(storages)
            seen.update(storages)
            assert all(tensor.is_contiguous() for tensor in tensors)
            spans = sorted((tensor.data_ptr(), tensor.data_ptr() + tensor.nbytes) for tensor in tensors)
            assert all(end <= start for (_, end), (start, _) in pairwise(spans))
    for state, value in zip(states, values, strict=True):
        while not stepper.complete(state):
            stepper.advance([state])
        with torch.inference_mode():
            expected = two_call_forecast(runtime.model, value, 257)
        torch.testing.assert_close(stepper.finalize(state), expected, rtol=1e-5, atol=1e-5)


def test_fused_history_statistics_keep_the_original_request_sizes(monkeypatch):
    from vtsfm.adapters.timesfm25.sign_batch import request_statistics

    values = context((512,) * 13)
    calls = []
    for name in ('mean', 'std'):
        method = getattr(torch.Tensor, name)

        def trace(x, *args, method=method, name=name, **kwargs):
            calls.append((name, len(x)))
            return method(x, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, trace)
    mean, std = request_statistics(values, (5, 8))
    assert sorted(calls) == [('mean', 5), ('mean', 8), ('std', 5), ('std', 8)]
    assert mean.shape == std.shape == (13, 1)


def test_fixed_export_batches_both_signs_and_keeps_b1_projections(runtime, monkeypatch):
    from benchmarks.engines.exports import tensor_forecaster

    inputs = context((2048,))
    with torch.inference_mode():
        expected = two_call_forecast(runtime.model, inputs, 96)
    decode, calls = runtime.model.decode, []
    layer = next(m for m in runtime.model.tokenizer.modules() if isinstance(m, torch.nn.Linear))
    linear, sizes = F.linear, []

    def record(horizon, values, padding):
        calls.append(len(values))
        return decode(horizon, values, padding)

    def project(values, weight, bias=None):
        if weight is layer.weight:
            sizes.append(len(values))
        return linear(values, weight, bias)

    monkeypatch.setattr(runtime.model, 'decode', record)
    monkeypatch.setattr(F, 'linear', project)
    module = tensor_forecaster('timesfm25', runtime)
    with torch.inference_mode():
        actual = module(inputs)
    assert calls == [2] and sizes == [1, 1]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def ragged_batch(groups, horizon):
    """One prepared request per tuple of lengths, left-padded with NaN to the widest history."""
    width = max(max(lengths) for lengths in groups)
    capabilities = TIMESFM25.execution_capabilities
    ragged = replace(capabilities, supports_ragged_batching=True)
    key = BatchKey(TIMESFM25.name, TIMESFM25.model_id, TIMESFM25.model_revision, width, horizon,
                   (0.1, 0.5, 0.9), execution_options=capabilities.execution_options)
    requests, originals = [], []
    for index, lengths in enumerate(groups):
        values = context(lengths, offset=index - 0.5)
        originals.append(values)
        padded = F.pad(values, (width - values.shape[1], 0), value=float('nan'))
        requests.append(PreparedRequest(BatchRequest(str(index), key, (1,) * len(lengths)), padded, lengths,
                                        torch.isfinite(padded), tuple(f'{index}-{j}' for j in range(len(lengths))),
                                        ragged))
    plan, = plan_batches([request.metadata for request in requests], max_rows=8, max_requests=len(requests))
    return PreparedBatch(plan, tuple(requests)), originals


def test_histories_with_the_same_patch_count_share_one_call_exactly(runtime, monkeypatch):
    monkeypatch.setattr(timesfm_runtime, '_supports_split_linear', lambda *_: True)
    batch, originals = ragged_batch([(40,), (33, 64), (50,)], 130)
    decode, decode_rows = runtime.model.decode, []

    def counted(horizon, inputs, masks):
        decode_rows.append(inputs.shape[0])
        return decode(horizon, inputs, masks)

    monkeypatch.setattr(runtime.model, 'decode', counted)
    results = runtime.execute(batch).split()
    # Four rows and both signs in one decode, as in an equal-length fused call.
    assert decode_rows == [8]
    monkeypatch.setattr(runtime.model, 'decode', decode)
    with torch.inference_mode():
        for index, values in enumerate(originals):
            alone = torch.cat([runtime.forecast(row[torch.isfinite(row)][None], 130) for row in values])
            torch.testing.assert_close(results[str(index)].values, alone[:, [0, 4, 8]], rtol=1e-5, atol=1e-5)


def test_unequal_histories_must_pad_to_the_same_patch_count(runtime):
    batch, _ = ragged_batch([(31,), (40,)], 64)
    with pytest.raises(ValueError, match='same patch count'):
        runtime.execute(batch)
    batch, _ = ragged_batch([(40,), (50,)], 64)
    request = batch.requests[0]
    observed = request.observed_mask.clone()
    observed[0, -1] = False  # A gap inside the history is not left padding.
    batch = PreparedBatch(batch.plan, (replace(request, observed_mask=observed), batch.requests[1]))
    with pytest.raises(ValueError, match='only after left padding'):
        runtime.execute(batch)


def test_any_shape_split_linear_applies_only_to_fused_requests_on_probed_gpus(monkeypatch):
    supports = timesfm_runtime._supports_fused_any_shape
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: device)
    inputs = SimpleNamespace(shape=torch.Size((2, 389)), device=(8, 0), is_cuda=True, dtype=torch.float32)
    assert not timesfm_runtime._supports_split_linear(inputs, None, 84, (1, 1))
    assert supports(inputs, (1, 1))
    assert not supports(inputs, None) and not supports(inputs, (2,))
    for probed in ((8, 6), (8, 9)):  # RTX A6000, L40S
        assert supports(SimpleNamespace(**(vars(inputs) | dict(device=probed))), (1, 1))
    for change in (dict(device=(8, 7)), dict(device=(9, 0)), dict(is_cuda=False), dict(dtype=torch.bfloat16)):
        assert not supports(SimpleNamespace(**(vars(inputs) | change)), (1, 1))
