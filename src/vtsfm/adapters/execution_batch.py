"""Combine compatible requests after vLLM assigns the worker slots.

Torch is imported inside the functions that run forecasts, so the scheduler
can count model calls with shape_key in a process without Torch.
"""

from dataclasses import replace
from itertools import groupby
import json
from pathlib import Path

from vtsfm.batching import BatchKey, BatchRequest, plan_batches
from vtsfm.execution import PreparedBatch, PreparedRequest
from vtsfm.precision import PRECISION_ENV, TF32_OVERRIDE_ENV


# Adapters whose native forecast at horizon H equals the first H steps of a
# longer forecast within the same output block (A100 native probe, FP32).
HORIZON_FUSION_ENV = 'VTSFM_FUSE_HORIZONS'
HORIZON_FUSION_ADAPTERS = ('timesfm25', 'toto2', 'moirai2')
# Longest horizon a fused call may run. Moirai feeds nine quantile paths back in
# every 64-step round, which multiplies the rounding difference between call
# shapes. Native calls with more equal-length rows first left the 1e-4 gate at step 197,
# inside block 193-256. No compared step up to 192 did.
HORIZON_FUSION_LIMITS = {'moirai2': 192}


def _require_fp32(name, environment):
    # Fused BF16 and TF32 forecasts drift from the same requests served alone (#145),
    # and the native probes behind these options ran in FP32 with TF32 disabled.
    if environment.get(PRECISION_ENV, 'fp32') != 'fp32' or environment.get(TF32_OVERRIDE_ENV, '0') != '0':
        raise ValueError(f'{name}=1 requires FP32 with TF32 disabled')


def enforce_fp32_for_fusion(runtime, name):
    """Pin strict FP32 matmuls in a worker that fuses requests.

    configure_precision() leaves PyTorch's process settings alone when no
    precision is requested, so a worker can inherit TF32 even though the
    environment checks above pass. Fused calls must match the same requests run
    alone, so set strict FP32 explicitly, and refuse a runtime built for another
    precision.
    """
    import torch

    precision = getattr(runtime, 'precision', 'fp32')
    if precision != 'fp32':
        raise ValueError(f'{name}=1 requires FP32 with TF32 disabled; the runtime uses {precision}')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def horizon_fusion_enabled(spec, environment):
    value = environment.get(HORIZON_FUSION_ENV, '0')
    if value not in ('0', '1'):
        raise ValueError(f'{HORIZON_FUSION_ENV} must be 0 or 1')
    if value == '1' and (spec is None or spec.name not in HORIZON_FUSION_ADAPTERS):
        raise ValueError(f'{HORIZON_FUSION_ENV}=1 supports only {", ".join(HORIZON_FUSION_ADAPTERS)}')
    if value == '1':
        _require_fp32(HORIZON_FUSION_ENV, environment)
    return value == '1'


# Adapters whose prepared batches accept masked left padding, so histories of
# different lengths can share a call (A100 native probe, FP32).
CONTEXT_FUSION_ENV = 'VTSFM_FUSE_CONTEXTS'
CONTEXT_FUSION_ADAPTERS = ('toto2', 'timesfm25')
# TimesFM normalizes over its history left-padded with masked zeros to the next
# input patch, so extra masked patches would change each row's statistics.
# Histories that pad to the same patch count get exactly the tensor, mask and
# statistics they would get alone. Other adapters share power-of-two buckets.
CONTEXT_FUSION_PATCH_BUCKETS = ('timesfm25',)


def context_fusion_enabled(spec, environment):
    value = environment.get(CONTEXT_FUSION_ENV, '0')
    if value not in ('0', '1'):
        raise ValueError(f'{CONTEXT_FUSION_ENV} must be 0 or 1')
    if value == '1' and (spec is None or spec.name not in CONTEXT_FUSION_ADAPTERS):
        raise ValueError(f'{CONTEXT_FUSION_ENV}=1 supports only {", ".join(CONTEXT_FUSION_ADAPTERS)}')
    if value == '1':
        _require_fp32(CONTEXT_FUSION_ENV, environment)
    return value == '1'


def _width_bucket(width, maximum, patch=None):
    if patch is not None:
        return min(-(-width // patch) * patch, maximum)
    # Histories up to the same power of two share a call, so masked padding
    # at most doubles a member's context, for short histories too.
    return min(1 << (width - 1).bit_length(), maximum)


def shape_key(spec, rows, lengths, horizon, max_rows, *, fuse_horizons=False, fuse_contexts=False):
    """Return the (width, horizon) group a request joins in execute_scheduled, or None if it runs alone.

    The scheduler uses the same key to count the separate model calls a step needs.
    """
    capabilities = spec.execution_capabilities
    width = max(lengths)
    if rows > max_rows or not (fuse_contexts or all(length == width for length in lengths)):
        return None
    if fuse_contexts:
        patch = capabilities.input_patch_size if spec.name in CONTEXT_FUSION_PATCH_BUCKETS else None
        width = _width_bucket(width, capabilities.max_context, patch)
    if fuse_horizons:
        # Horizons in one output block may share a call. For Toto the decoded patch
        # count still grows with the horizon, so short members pay for the longest.
        block = capabilities.output_block_size
        ceiling = min(-(-horizon // block) * block, capabilities.max_horizon)
        # Past the adapter's measured range, only equal horizons share a call.
        if ceiling <= HORIZON_FUSION_LIMITS.get(spec.name, capabilities.max_horizon):
            horizon = ceiling
    return width, horizon


def write_call_trace(trace_path, kind, members, horizon=None, width=None, cost_for_shape=None):
    """Append one model call to the VTSFM_FORECAST_BATCH_TRACE JSON-lines file, if set."""
    if trace_path is None:
        return
    first = members[0]
    horizon = first.horizon if horizon is None else horizon
    width = first.context.shape[1] if width is None else width
    work = sum(cost_for_shape(len(request.item_ids), width, horizon).work_units
               for request in members) if cost_for_shape is not None else None
    with Path(trace_path).open('a') as stream:
        stream.write(json.dumps({
            'kind': kind, 'request_ids': [request.request_id for request in members],
            'rows': sum(len(request.item_ids) for request in members),
            'horizon': horizon, 'context_length': width,
            'execution_work': work,
        }) + '\n')


def execute_scheduled(runtime, spec, requests, max_rows, trace_path=None, *, limits=None, cost_for_shape=None,
                      fuse_horizons=False, fuse_contexts=False):
    """Yield one [series, native quantiles, horizon] tensor per worker slot.

    With fuse_horizons, requests whose horizons end in the same output block
    share one call at the longest horizon, and each output keeps only its own
    steps. Blocks that end past the adapter's HORIZON_FUSION_LIMITS entry do not fuse. Requests with full histories and the same shape can share a call, even
    when other shapes are scheduled between them. Keep a request separate if
    it exceeds the fusion limit. Ragged requests run alone, in slot order.

    With fuse_contexts, requests whose history widths round up to the same
    power of two (TimesFM: the same number of 32-point patches) share a call. Shorter histories, including ragged requests,
    get masked NaN padding on the left up to the widest member.
    """
    import torch

    capabilities = spec.execution_capabilities
    prepared_capabilities = (replace(capabilities, supports_ragged_batching=True)
                             if fuse_contexts else capabilities)

    def eligible(request):
        return shape_key(spec, len(request.item_ids), request.context_lengths, request.horizon, max_rows,
                         fuse_horizons=fuse_horizons, fuse_contexts=fuse_contexts) is not None

    def trace(kind, members, horizon=None, width=None):
        write_call_trace(trace_path, kind, members, horizon, width, cost_for_shape)

    def single(request):
        values = runtime.forecast(request.context, request.horizon)
        trace('single', (request,))
        return values

    # Group compatible requests across the whole step, not only adjacent
    # ones, so mixed traffic such as A B A B can share two calls instead of
    # four. Each output still returns in worker slot order.
    results = {}
    by_id = {}
    groups = {}
    for request in requests:
        if not eligible(request):
            continue
        by_id[request.request_id] = request
        # Use all native quantiles in the key. Each client can request a subset.
        width, horizon = shape_key(spec, len(request.item_ids), request.context_lengths, request.horizon,
                                   max_rows, fuse_horizons=fuse_horizons, fuse_contexts=fuse_contexts)
        key = BatchKey(spec.name, spec.model_id, spec.model_revision, width, horizon, capabilities.quantiles,
                       execution_options=capabilities.execution_options)
        groups.setdefault(key, []).append(
            BatchRequest(request.request_id, key, (1,) * len(request.item_ids)))

    for key, compatible in groups.items():
        row_cap = max_rows
        if limits is not None:
            # The call runs at the longest scheduled horizon, so charge that and not the
            # block ceiling. Short members can still get a tighter cap than they would alone.
            longest = max(by_id[request.request_id].horizon for request in compatible)
            widest = max(by_id[request.request_id].context.shape[1] for request in compatible)
            cost = cost_for_shape(1, widest, longest)
            row_cap = min(row_cap, limits.execution_row_cap(cost.work_units))
        for fits, group in groupby(compatible, key=lambda request: request.row_count <= row_cap):
            if not fits:
                for request in group:
                    results[request.request_id] = single(by_id[request.request_id])
                continue
            # The scheduler already limits requests per step. A second cap would
            # split batches that fit the row and work limits (#75).
            for plan in plan_batches(group, max_rows=row_cap, max_requests=len(requests)):
                members = tuple(by_id[part.request_id] for part in plan.request_slices)
                if len(members) == 1:
                    results[members[0].request_id] = single(members[0])
                    continue
                # Run at the longest member horizon, not the bucket ceiling.
                horizon = max(request.horizon for request in members)
                width = max(request.context.shape[1] for request in members)
                plan = replace(plan, key=replace(plan.key, prediction_length=horizon, context_length=width))
                prepared = []
                for request in members:
                    context = request.context
                    if fuse_contexts:
                        # Left-pad to the widest member and mark only each row's own history.
                        context = torch.nn.functional.pad(context, (width - context.shape[1], 0), value=float('nan'))
                        lengths = torch.tensor(request.context_lengths, device=context.device)
                        observed = torch.arange(width, device=context.device) >= (width - lengths).unsqueeze(-1)
                    else:
                        observed = torch.ones_like(context, dtype=torch.bool)
                    prepared.append(PreparedRequest(
                        BatchRequest(request.request_id, plan.key, (1,) * len(request.item_ids)),
                        context, request.context_lengths, observed, request.item_ids, prepared_capabilities))
                outputs = runtime.execute(PreparedBatch(plan, tuple(prepared))).split()
                trace('batch', members, horizon, width)
                for request in members:
                    values = outputs[request.request_id].values
                    if request.horizon != horizon:
                        # Copy so the short forecast does not keep the longer tensor alive.
                        values = values[..., :request.horizon].clone()
                    results[request.request_id] = values

    for request in requests:
        if request.request_id in results:
            yield results.pop(request.request_id)
        else:
            yield single(request)
