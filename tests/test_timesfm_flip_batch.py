"""One stacked normal+flipped decode matches the original two-call flip invariance."""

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
from vtsfm.adapters.timesfm25.spec import TIMESFM25  # noqa: E402
from vtsfm.adapters.timesfm25.stepping import TimesFMStepper  # noqa: E402
from vtsfm.batching import BatchKey, BatchRequest, plan_batches  # noqa: E402
from vtsfm.execution import PreparedBatch, PreparedRequest  # noqa: E402


@pytest.fixture(params=[True, False], ids=['fused-qkv', 'separate-qkv'])
def runtime(request):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    actual = object.__new__(TimesFMRuntime)
    actual.model = tiny_model(request.param)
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
    # Rows are independent, but GEMM blocking depends on the row count, so a
    # 2x-row call is not bitwise identical: CPU differences are a few FP32 ulps
    # (<= 4e-6 at magnitude ~10). The serving parity gate is 1e-4.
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
        runtime.flip_layout = 'packed'
        runtime.fixed_forecast = SimpleNamespace(try_forecast=lambda *_: None, split_flips=True)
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


def test_flip_ablation_preserves_native_linear_rows_in_one_decode(runtime, monkeypatch):
    from benchmarks.timesfm_flip_ablation import decode_pair

    runtime.flip_layout = 'split-linear'
    runtime._split_linear_rows = timesfm_runtime._install_split_linear(runtime.model)
    inputs = context((64,) * 5)
    padding = ~torch.isfinite(inputs)
    decode, calls = runtime.model.decode, []

    def counted(horizon, values, masks):
        calls.append((values.shape[0], runtime._split_linear_rows.get()))
        return decode(horizon, values, masks)

    monkeypatch.setattr(runtime.model, 'decode', counted)
    with torch.inference_mode():
        packed = decode_pair(runtime, inputs, padding, 96, split_flips=False)
        assert not runtime._split_linear_rows.get()
        split = decode_pair(runtime, inputs, padding, 96, split_flips=True)
    assert calls == [(10, 5), (5, 0), (5, 0)]
    torch.testing.assert_close(packed, split, rtol=0, atol=0)


def test_split_linear_limits_projection_splitting_to_active_decode(runtime, monkeypatch):
    runtime.flip_layout = 'split-linear'
    original_keys = tuple(runtime.model.state_dict())
    runtime._split_linear_rows = timesfm_runtime._install_split_linear(runtime.model)
    assert tuple(runtime.model.state_dict()) == original_keys
    first_linear = next(module for module in runtime.model.modules() if isinstance(module, torch.nn.Linear))
    other_model = torch.nn.Sequential(torch.nn.Linear(3, 4))
    timesfm_runtime._install_split_linear(other_model)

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
                        lambda _context, observed, _horizon: bool(observed.all()))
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


@pytest.mark.parametrize('shape,expected_decode_rows', [(CHILLER_GRAPH_SHAPE, [2, 2]), (FUSED_GRAPH_SHAPE, [4])],
                         ids=['split-flips', 'packed-flips'])
def test_prepared_batch_fallback_uses_fixed_forecast_flip_layout(runtime, monkeypatch, shape, expected_decode_rows):
    values, horizon = context((64, 64), -0.5), 33
    capabilities = TIMESFM25.execution_capabilities
    key = BatchKey(TIMESFM25.name, TIMESFM25.model_id, TIMESFM25.model_revision, 64, horizon,
                   (0.1, 0.5, 0.9), execution_options=capabilities.execution_options)
    metadata = BatchRequest('fallback', key, (1, 1))
    request = PreparedRequest(metadata, values, (64, 64), torch.isfinite(values), ('a', 'b'), capabilities)
    plan, = plan_batches([metadata], max_rows=2, max_requests=1)
    batch = PreparedBatch(plan, (request,))
    runtime.flip_layout = 'packed'
    runtime.fixed_forecast = ServingFixedForecast('dense-graph', shape)
    expected = runtime.forecast(values, horizon)[:, [0, 4, 8]]
    decode, decode_rows = runtime.model.decode, []

    def counted(horizon, inputs, masks):
        decode_rows.append(inputs.shape[0])
        return decode(horizon, inputs, masks)

    monkeypatch.setattr(runtime.model, 'decode', counted)
    actual = runtime.execute(batch).values
    assert decode_rows == expected_decode_rows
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
    # Layers can share an allocation within one request and sign. Their views must be disjoint.
    owners = set()
    for state in states:
        for stream in state.passes:
            tensors = [t for cache in stream.caches for t in (cache.key, cache.value)]
            storage = {t.untyped_storage().data_ptr() for t in tensors}
            assert owners.isdisjoint(storage)
            owners.update(storage)
            assert all(t.is_contiguous() for t in tensors)
            spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in tensors)
            assert all(end <= start for (_, end), (start, _) in zip(spans, spans[1:]))
    for state, value in zip(states, values, strict=True):
        while not stepper.complete(state):
            stepper.advance([state])
        with torch.inference_mode():
            expected = two_call_forecast(runtime.model, value, 257)
        torch.testing.assert_close(stepper.finalize(state), expected, rtol=1e-5, atol=1e-5)
