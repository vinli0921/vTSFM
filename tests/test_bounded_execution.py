"""Checkpoint-free tests of the live whole-forecast planner on CPU tensors."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest


@pytest.fixture
def torch():
    return pytest.importorskip('torch')


def _request(torch, identity, rows=2, horizon=129, lengths=None):
    lengths = lengths or (32,) * rows
    context = torch.full((rows, max(lengths)), float('nan'))
    for index, length in enumerate(lengths):
        context[index, -length:] = float(ord(identity[0]) + index)
    return SimpleNamespace(request_id=identity, item_ids=tuple(f'{identity}-{i}' for i in range(rows)),
                           context=context, context_lengths=lengths, horizon=horizon)


class _Runtime:
    """Distinct row fingerprints make incorrect splitting/routing observable."""

    def __init__(self, torch):
        self.torch, self.calls = torch, []

    def _values(self, context, horizon):
        return context[:, -1, None, None].expand(len(context), 9, horizon).clone()

    def forecast(self, context, horizon):
        self.calls.append(('single', len(context), horizon))
        return self._values(context, horizon)

    def execute(self, batch):
        from vtsfm.execution import ExecutionResult

        context = self.torch.cat([request.context for request in batch.requests])
        self.calls.append(('batch', len(context), batch.plan.key.prediction_length))
        return ExecutionResult(batch, self._values(context, batch.plan.key.prediction_length))


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2', 'moirai2'])
def test_live_planner_splits_individually_valid_requests_at_aggregate_work_limit(torch, adapter, tmp_path):
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import execute_scheduled
    from vtsfm.admission import resolve_cost

    spec = get_adapter(adapter)
    cost = resolve_cost(spec)
    limits = replace(spec.admission_limits, max_execution_work=cost(4, 32, 129).work_units)
    requests = [_request(torch, identity) for identity in ('A', 'B', 'C')]
    for request in requests:
        limits.validate_request(cost(2, 32, 129))
    runtime = _Runtime(torch)
    trace = tmp_path / 'calls.jsonl'
    outputs = list(execute_scheduled(runtime, spec, requests, 8, str(trace),
                                    limits=limits, cost_for_shape=cost))
    assert runtime.calls == [('batch', 4, 129), ('single', 2, 129)]
    assert len(outputs) == len(requests)
    for request, result in zip(requests, outputs, strict=True):
        assert torch.equal(result, runtime._values(request.context, request.horizon))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [event['request_ids'] for event in events] == [['A', 'B'], ['C']]
    assert all(event['execution_work'] <= limits.max_execution_work for event in events)


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2', 'moirai2'])
def test_live_planner_keeps_ragged_incompatible_and_above_fusion_cap_requests_isolated(torch, adapter):
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import execute_scheduled
    from vtsfm.admission import resolve_cost

    spec = get_adapter(adapter)
    cost = resolve_cost(spec)
    requests = [_request(torch, 'A', rows=3),  # Fits admission, exceeds opt-in fusion cap.
                _request(torch, 'B', lengths=(31, 32)),  # Ragged remains isolated.
                _request(torch, 'C', horizon=128),
                _request(torch, 'D', horizon=129)]  # Different horizon cannot fuse with C.
    runtime = _Runtime(torch)
    outputs = list(execute_scheduled(runtime, spec, requests, 2,
                                    limits=spec.admission_limits, cost_for_shape=cost))
    # Fused groups run before deferred single requests; outputs keep slot order.
    assert sorted(runtime.calls) == sorted([('single', 3, 129), ('single', 2, 129),
                                            ('single', 2, 128), ('single', 2, 129)])
    for request, result in zip(requests, outputs, strict=True):
        assert torch.equal(result, runtime._values(request.context, request.horizon))


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2', 'moirai2'])
def test_live_planner_fuses_every_scheduled_request_within_row_and_work_limits(torch, adapter, tmp_path):
    """#75: sixteen scheduled batch-1 requests share one call, not four calls of four."""
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import execute_scheduled
    from vtsfm.admission import resolve_cost

    spec = get_adapter(adapter)
    cost = resolve_cost(spec)
    limits = replace(spec.admission_limits, max_scheduled_requests=16)
    requests = [_request(torch, f'{chr(65 + index)}{index}', rows=1) for index in range(16)]
    runtime = _Runtime(torch)
    row_cap = limits.execution_row_cap(cost(1, 32, 129).work_units)
    trace = tmp_path / 'calls.jsonl'
    outputs = list(execute_scheduled(runtime, spec, requests, 16, str(trace),
                                     limits=limits, cost_for_shape=cost))
    sizes = [len(json.loads(line)['request_ids']) for line in trace.read_text().splitlines()]
    assert sizes == [min(16, row_cap)] * (16 // min(16, row_cap))
    for request, result in zip(requests, outputs, strict=True):
        assert torch.equal(result, runtime._values(request.context, request.horizon))


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2', 'moirai2'])
def test_live_planner_fuses_matching_shapes_that_are_not_adjacent(torch, adapter, tmp_path):
    """Interleaved shapes A B A B share two calls and still return in slot order."""
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import execute_scheduled
    from vtsfm.admission import resolve_cost

    spec = get_adapter(adapter)
    cost = resolve_cost(spec)
    # E is ragged: rows of 31 and 32 points padded to width 32, at A and C's horizon.
    # A, E and C would fill exactly four rows, so a planner that stopped excluding
    # ragged requests would put E into A and C's call.
    requests = [_request(torch, 'A', rows=1, horizon=128), _request(torch, 'B', rows=1, horizon=129),
                _request(torch, 'E', rows=2, lengths=(31, 32), horizon=128),
                _request(torch, 'C', rows=1, horizon=128), _request(torch, 'D', rows=1, horizon=129)]
    runtime = _Runtime(torch)
    trace = tmp_path / 'calls.jsonl'
    outputs = list(execute_scheduled(runtime, spec, requests, 4, str(trace),
                                     limits=spec.admission_limits, cost_for_shape=cost))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    calls = [(event['kind'], event['request_ids']) for event in events]
    assert sorted(calls) == [('batch', ['A', 'C']), ('batch', ['B', 'D']), ('single', ['E'])]
    assert len(outputs) == len(requests)
    for request, result in zip(requests, outputs, strict=True):
        assert torch.equal(result, runtime._values(request.context, request.horizon))


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2'])
def test_horizon_fusion_shares_one_call_within_an_output_block(torch, adapter, tmp_path):
    """Opt-in: horizons in one output block run at the longest one; outputs are cropped copies."""
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import execute_scheduled
    from vtsfm.admission import resolve_cost

    spec = get_adapter(adapter)
    cost = resolve_cost(spec)
    block = spec.execution_capabilities.output_block_size
    requests = [_request(torch, 'A', rows=1, horizon=17), _request(torch, 'B', rows=1, horizon=block),
                _request(torch, 'C', rows=1, horizon=block + 1),  # Next block: stays separate.
                _request(torch, 'D', rows=1, horizon=96)]
    runtime = _Runtime(torch)
    trace = tmp_path / 'calls.jsonl'
    outputs = list(execute_scheduled(runtime, spec, requests, 4, str(trace), limits=spec.admission_limits,
                                     cost_for_shape=cost, fuse_horizons=True))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [(event['kind'], event['request_ids'], event['horizon']) for event in events] == [
        ('batch', ['A', 'B', 'D'], block), ('single', ['C'], block + 1)]
    assert events[0]['execution_work'] == cost(3, 32, block).work_units
    for request, result in zip(requests, outputs, strict=True):
        assert torch.equal(result, runtime._values(request.context, request.horizon))
        assert result.shape[-1] == request.horizon and result.is_contiguous()

    # The longest member, not the block ceiling, sets the executed horizon.
    runtime = _Runtime(torch)
    short = [_request(torch, 'A', rows=1, horizon=17), _request(torch, 'B', rows=1, horizon=33)]
    list(execute_scheduled(runtime, spec, short, 4, limits=spec.admission_limits,
                           cost_for_shape=cost, fuse_horizons=True))
    assert runtime.calls == [('batch', 2, 33)]
    # Default behaviour is unchanged.
    runtime = _Runtime(torch)
    list(execute_scheduled(runtime, spec, short, 4, limits=spec.admission_limits, cost_for_shape=cost))
    assert sorted(runtime.calls) == [('single', 1, 17), ('single', 1, 33)]


def test_moirai_horizon_fusion_stops_at_its_measured_limit(torch, tmp_path):
    """Moirai blocks that end by step 192 fuse. Longer blocks share a call only at equal horizons."""
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import HORIZON_FUSION_LIMITS, execute_scheduled
    from vtsfm.admission import resolve_cost

    spec = get_adapter('moirai2')
    cost = resolve_cost(spec)
    assert HORIZON_FUSION_LIMITS['moirai2'] == 192 and spec.execution_capabilities.output_block_size == 64
    requests = [_request(torch, name, rows=1, horizon=horizon) for name, horizon in (
        ('A', 129), ('B', 192),   # Block 129 to 192: fused at 192.
        ('C', 193), ('D', 256),   # Block 193 to 256 ends past the limit: separate.
        ('E', 256),               # Equal horizons still share a call.
        ('F', 96), ('G', 65))]    # Block 65 to 128: fused at 96, not at the block ceiling.
    runtime = _Runtime(torch)
    trace = tmp_path / 'calls.jsonl'
    outputs = list(execute_scheduled(runtime, spec, requests, 8, str(trace), limits=spec.admission_limits,
                                     cost_for_shape=cost, fuse_horizons=True))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [(event['kind'], event['request_ids'], event['horizon']) for event in events] == [
        ('batch', ['A', 'B'], 192), ('single', ['C'], 193), ('batch', ['D', 'E'], 256), ('batch', ['F', 'G'], 96)]
    for request, result in zip(requests, outputs, strict=True):
        assert torch.equal(result, runtime._values(request.context, request.horizon))
        assert result.shape[-1] == request.horizon


def test_moirai_request_split_lifts_the_horizon_fusion_limit(torch, tmp_path, monkeypatch):
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import execute_scheduled, horizon_fusion_limit
    from vtsfm.admission import resolve_cost

    spec = get_adapter('moirai2')
    assert horizon_fusion_limit(spec, {}) == 192
    assert horizon_fusion_limit(get_adapter('toto2'), {'VTSFM_MOIRAI_REQUEST_SPLIT': '1'}) == \
        get_adapter('toto2').execution_capabilities.max_horizon
    monkeypatch.setenv('VTSFM_MOIRAI_REQUEST_SPLIT', '1')
    assert horizon_fusion_limit(spec) == spec.execution_capabilities.max_horizon
    requests = [_request(torch, name, rows=1, horizon=horizon) for name, horizon in (('C', 193), ('D', 256), ('E', 1000))]
    runtime = _Runtime(torch)
    trace = tmp_path / 'calls.jsonl'
    outputs = list(execute_scheduled(runtime, spec, requests, 8, str(trace), limits=spec.admission_limits,
                                     cost_for_shape=resolve_cost(spec), fuse_horizons=True))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [(event['kind'], event['request_ids'], event['horizon']) for event in events] == [
        ('batch', ['C', 'D'], 256), ('single', ['E'], 1000)]
    for request, result in zip(requests, outputs, strict=True):
        assert torch.equal(result, runtime._values(request.context, request.horizon))
        assert result.shape[-1] == request.horizon


def test_horizon_fusion_charges_the_longest_scheduled_horizon(torch):
    """A tight work limit that fits the scheduled horizons must not be charged at the block ceiling."""
    from dataclasses import replace
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import execute_scheduled
    from vtsfm.admission import resolve_cost

    spec = get_adapter('toto2')
    cost = resolve_cost(spec)
    limits = replace(spec.admission_limits, max_execution_work=cost(4, 32, 64).work_units)
    ceiling = spec.execution_capabilities.output_block_size
    assert limits.execution_row_cap(cost(1, 32, ceiling).work_units) < 4
    requests = [_request(torch, name, rows=1, horizon=horizon)
                for name, horizon in (('A', 33), ('B', 64), ('C', 48), ('D', 64))]
    runtime = _Runtime(torch)
    list(execute_scheduled(runtime, spec, requests, 16, limits=limits, cost_for_shape=cost, fuse_horizons=True))
    assert runtime.calls == [('batch', 4, 64)]


def test_horizon_fusion_is_opt_in_and_limited_to_probed_adapters(torch):
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import HORIZON_FUSION_ENV, horizon_fusion_enabled

    for adapter in ('timesfm25', 'toto2', 'moirai2'):
        assert not horizon_fusion_enabled(get_adapter(adapter), {})
        assert horizon_fusion_enabled(get_adapter(adapter), {HORIZON_FUSION_ENV: '1'})
    with pytest.raises(ValueError, match='supports only'):
        horizon_fusion_enabled(None, {HORIZON_FUSION_ENV: '1'})
    with pytest.raises(ValueError, match='must be 0 or 1'):
        horizon_fusion_enabled(get_adapter('toto2'), {HORIZON_FUSION_ENV: 'yes'})
    for reduced in ({'VTSFM_PRECISION': 'bf16'}, {'VTSFM_PRECISION': 'tf32', 'NVIDIA_TF32_OVERRIDE': '1'},
                    {'NVIDIA_TF32_OVERRIDE': '1'}):
        with pytest.raises(ValueError, match='requires FP32'):
            horizon_fusion_enabled(get_adapter('toto2'), {HORIZON_FUSION_ENV: '1', **reduced})
        assert not horizon_fusion_enabled(get_adapter('toto2'), reduced)
    assert horizon_fusion_enabled(get_adapter('toto2'), {HORIZON_FUSION_ENV: '1', 'VTSFM_PRECISION': 'fp32',
                                                         'NVIDIA_TF32_OVERRIDE': '0'})


def test_context_fusion_pads_and_masks_shorter_histories(torch, tmp_path):
    """Opt-in (Toto): widths in one power-of-two bucket share a call with masked left padding."""
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import (
        CONTEXT_FUSION_ENV, context_fusion_enabled, execute_scheduled)
    from vtsfm.admission import resolve_cost
    from vtsfm.execution import ExecutionResult

    spec = get_adapter('toto2')
    cost = resolve_cost(spec)

    class Runtime(_Runtime):
        def execute(self, batch):
            width = batch.plan.key.context_length
            rows = []
            for request in batch.requests:
                assert request.context.shape[1] == width and request.capabilities.supports_ragged_batching
                for row, mask, length in zip(request.context, request.observed_mask, request.context_lengths):
                    assert mask.tolist() == [False] * (width - length) + [True] * length
                    assert torch.isnan(row[~mask]).all() and torch.isfinite(row[mask]).all()
                rows.append(request.context)
            context = torch.cat(rows)
            self.calls.append(('batch', len(context), width, batch.plan.key.prediction_length))
            return ExecutionResult(batch, self._values(context, batch.plan.key.prediction_length))

    requests = [_request(torch, 'A', rows=1, lengths=(100,)), _request(torch, 'B', rows=1, lengths=(128,)),
                _request(torch, 'C', rows=2, lengths=(70, 90)),  # Ragged joins the same bucket.
                _request(torch, 'D', rows=1, lengths=(129,))]  # Next power of two: separate.
    runtime = Runtime(torch)
    trace = tmp_path / 'calls.jsonl'
    outputs = list(execute_scheduled(runtime, spec, requests, 8, str(trace), limits=spec.admission_limits,
                                     cost_for_shape=cost, fuse_contexts=True))
    assert runtime.calls == [('batch', 4, 128, 129), ('single', 1, 129)]
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert events[0]['request_ids'] == ['A', 'B', 'C'] and events[0]['context_length'] == 128
    assert events[0]['execution_work'] == cost(4, 128, 129).work_units
    for request, result in zip(requests, outputs, strict=True):
        assert torch.equal(result, runtime._values(request.context, request.horizon))

    assert context_fusion_enabled(spec, {CONTEXT_FUSION_ENV: '1'}) and not context_fusion_enabled(spec, {})
    with pytest.raises(ValueError, match='supports only'):
        context_fusion_enabled(get_adapter('moirai2'), {CONTEXT_FUSION_ENV: '1'})
    for reduced in ({'VTSFM_PRECISION': 'bf16'}, {'VTSFM_PRECISION': 'tf32', 'NVIDIA_TF32_OVERRIDE': '1'},
                    {'NVIDIA_TF32_OVERRIDE': '1'}):
        with pytest.raises(ValueError, match='requires FP32'):
            context_fusion_enabled(spec, {CONTEXT_FUSION_ENV: '1', **reduced})
        assert not context_fusion_enabled(spec, reduced)


def test_timesfm_context_fusion_shares_calls_only_within_one_input_patch(torch, tmp_path):
    """TimesFM pads each history to whole 32-point patches, so only the patch count may match."""
    from vtsfm.adapters import get_adapter
    from vtsfm.adapters.execution_batch import CONTEXT_FUSION_ENV, context_fusion_enabled, execute_scheduled
    from vtsfm.admission import resolve_cost
    from vtsfm.execution import ExecutionResult

    spec = get_adapter('timesfm25')
    assert context_fusion_enabled(spec, {CONTEXT_FUSION_ENV: '1'})

    class Runtime(_Runtime):
        def execute(self, batch):
            width = batch.plan.key.context_length
            for request in batch.requests:
                for mask, length in zip(request.observed_mask, request.context_lengths):
                    assert mask.tolist() == [False] * (width - length) + [True] * length
            context = torch.cat([request.context for request in batch.requests])
            self.calls.append(('batch', len(context), width, batch.plan.key.prediction_length))
            return ExecutionResult(batch, self._values(context, batch.plan.key.prediction_length))

    requests = [_request(torch, 'A', rows=1, lengths=(389,), horizon=84),
                _request(torch, 'B', rows=1, lengths=(400,), horizon=124),
                _request(torch, 'C', rows=1, lengths=(415,), horizon=60),  # Next patch: 416 is 13 patches, 415 too.
                _request(torch, 'D', rows=1, lengths=(417,), horizon=84),  # 14 patches: separate.
                _request(torch, 'E', rows=1, lengths=(390,), horizon=129)]  # Next output block: separate.
    runtime = Runtime(torch)
    outputs = list(execute_scheduled(runtime, spec, requests, 8, str(tmp_path / 'calls.jsonl'),
                                     limits=spec.admission_limits, cost_for_shape=resolve_cost(spec),
                                     fuse_horizons=True, fuse_contexts=True))
    assert sorted(runtime.calls, key=str) == sorted([('batch', 3, 415, 124), ('single', 1, 84), ('single', 1, 129)],
                                                    key=str)
    for request, result in zip(requests, outputs, strict=True):
        assert torch.equal(result, runtime._values(request.context, request.horizon))


def test_fusion_pins_strict_fp32_even_when_the_worker_inherited_tf32(torch):
    from vtsfm.adapters.execution_batch import HORIZON_FUSION_ENV, enforce_fp32_for_fusion

    saved = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
             torch.backends.cudnn.allow_tf32)
    try:
        # Both precision variables unset: configure_precision() keeps these inherited settings.
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        enforce_fp32_for_fusion(SimpleNamespace(precision='fp32'), HORIZON_FUSION_ENV)
        assert torch.get_float32_matmul_precision() == 'highest'
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        for precision in ('tf32', 'bf16'):
            with pytest.raises(ValueError, match='requires FP32'):
                enforce_fp32_for_fusion(SimpleNamespace(precision=precision), HORIZON_FUSION_ENV)
    finally:
        torch.set_float32_matmul_precision(saved[0])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[1:]


def test_context_buckets_keep_short_histories_within_twice_their_width(torch):
    from vtsfm.adapters.execution_batch import _width_bucket

    # 16 and 17 sit on opposite sides of a power of two, so they never share a call.
    assert _width_bucket(16, 8192) == 16 and _width_bucket(17, 8192) == 32
    assert [_width_bucket(width, 8192) for width in (1, 2, 3, 5, 9, 33, 64, 65)] == [1, 2, 4, 8, 16, 64, 64, 128]
    for width in range(1, 8193):
        assert width <= _width_bucket(width, 8192) < 2 * width or width == 1
    assert _width_bucket(5000, 7168) == 7168
