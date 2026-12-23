"""Find where a TimesFM call's time goes at small shapes (the TimesFM counterpart of toto_floor_probe.py).

One variant per process, since the runtime reads its settings at construction:
  default      eager FP32, TF32 off, default flip layout (split-linear installed). Off SM80, and on SM80 outside
               _SPLIT_LINEAR_SHAPES, each request runs two decodes (one per sign) and a multi-request batch
               runs one _forecast_body per request, as default serving does
  fuse         default plus runtime.split_linear_any_shape = True, as the worker sets for VTSFM_FUSE_CONTEXTS=1:
               a multi-request batch runs one decode for all requests and both signs, with per-request
               projection sizes (only differs from default when requests > 1, on SM80/86/89)
  graph        the full-forecast CUDA graph owner (ServingFixedForecast 'dense-graph' around FixedForecast)

Requests go through TimesFMRuntime.execute on MetroPT windows, one row each, all nine quantiles. Per case:
median of 10 CUDA-synced calls after warmup (the first call is timed separately). The default variant also
records a torch.profiler trace summary, a stage split and the model passes per call (transformer layer 0
calls: one prefill plus one per further 128-point block, per decode). Outputs are saved so `compare` can
check each variant against default.

Graph geometries (rows, context, horizon):
  serving  (2, 512, 1024)   the HTTP graph-mode default: ONE request with two series (file tag b2)
  fused    (4, 2048, 96)    the W3 shape: one to four single-row requests, padded to four rows (1 and 4 run)
  adhoc    (n, w, h)        each of SHAPES x COUNTS, the owner built for n single-row requests; FixedForecast
                            accepts any rows <= 16, context <= 8192, horizon <= 1024, but serving only
                            validates the two shapes above (and 5/512/96), so these are off-envelope
The default and fuse variants also run the serving and fused geometries eagerly as the compare reference.
capture_s is the owner's construction (warmups plus capture); the probe calls execute() directly, so it skips
the serving-side checks of VTSFM_TIMESFM_FORECAST_MODE (slots, admission).

Run on an idle GPU in .venv-timesfm25 with PYTHONPATH=src:tests:.:
  python benchmarks/timesfm_floor_probe.py run OUT_DIR VARIANT data.npz
  python benchmarks/timesfm_floor_probe.py compare OUT_DIR
"""
import json
import os
import sys
import time

SHAPES = [(512, 96), (2048, 720)]
COUNTS = (1, 8)
REPEATS = 10
# (graph owner kind, width, horizon, requests, rows per request)
EXTRA_CASES = [('serving', 512, 1024, 1, 2), ('fused', 2048, 96, 1, 1), ('fused', 2048, 96, 4, 1)]


def compare(out_dir):
    import torch

    report = {}
    for name in sorted(os.listdir(out_dir)):
        if not name.endswith('.pt') or name.startswith('default-'):
            continue
        variant, case = name[:-3].split('-', 1)
        reference_path = os.path.join(out_dir, f'default-{case}.pt')
        if not os.path.exists(reference_path):
            report[f'{variant} {case}'] = {'error': 'no default output for this case'}
            continue
        reference = torch.load(reference_path)
        values = torch.load(os.path.join(out_dir, name))
        report[f'{variant} {case}'] = {'bit_identical': torch.equal(values, reference),
                                       'max_abs': float((values - reference).abs().max())}
    print(json.dumps(report, indent=1))


if sys.argv[1] == 'compare':
    compare(sys.argv[2])
    sys.exit(0)

out_dir, variant, data_path = sys.argv[2], sys.argv[3], sys.argv[4]
if variant not in ('default', 'fuse', 'graph'):
    raise SystemExit(f'unknown variant {variant!r}')
os.environ.update(VTSFM_PRECISION='fp32', NVIDIA_TF32_OVERRIDE='0', VTSFM_FORECAST_EXECUTION='eager')

from pathlib import Path  # noqa: E402 (settings must be in the environment before the runtime loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
import torch  # noqa: E402

from vtsfm.adapters.timesfm25.runtime import TimesFMRuntime  # noqa: E402
from vtsfm.adapters.timesfm25.spec import FORECAST_SETTINGS, MODEL_ID, MODEL_REVISION, TIMESFM25  # noqa: E402
from vtsfm.batching import BatchKey, BatchRequest, plan_batches  # noqa: E402
from vtsfm.execution import PreparedBatch, PreparedRequest  # noqa: E402

directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = TimesFMRuntime({})
runtime.model.load_state_dict(load_file(str(directory / 'model.safetensors')))
runtime.model.cuda().float().eval()
if variant == 'fuse':
    runtime.split_linear_any_shape = True
print('variant', variant, 'flip_layout', runtime.flip_layout, 'compile_scope', runtime.compile_scope,
      'split_linear_any_shape', runtime.split_linear_any_shape, 'precision', runtime.precision,
      'tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0),
      'capability', torch.cuda.get_device_capability(0), flush=True)
if variant == 'graph':
    print('note: graph geometries are serving 2x512/1024 (one two-series request), fused W3 4x2048/96 '
          '(1 and 4 single-row requests) and off-envelope ad hoc owners for SHAPES', SHAPES, 'x', COUNTS, flush=True)
histories = np.asarray(np.load(data_path)['series'], dtype=np.float64)
device = torch.device('cuda')
capabilities = TIMESFM25.execution_capabilities


def window(index, width):
    channel = index % histories.shape[0]
    start = (index * 389 + 97) % (histories.shape[1] - width)
    return histories[channel, start:start + width]


def requests(count, width, horizon, rows=1):
    """``count`` requests of ``rows`` series each; series index runs across requests."""
    key = BatchKey(TIMESFM25.name, TIMESFM25.model_id, TIMESFM25.model_revision, width, horizon,
                   FORECAST_SETTINGS.quantiles, execution_options=capabilities.execution_options)
    out = []
    for index in range(count):
        series = [window(index * rows + row, width) for row in range(rows)]
        context = torch.tensor(np.stack(series), dtype=torch.float32, device=device)
        out.append(PreparedRequest(
            BatchRequest(f'r{index}', key, (1,) * rows), context, (width,) * rows,
            torch.ones_like(context, dtype=torch.bool), tuple(f'r{index}-{row}' for row in range(rows)), capabilities))
    return out


def plan(*prepared):
    rows = sum(len(request.item_ids) for request in prepared)
    batch_plan, = plan_batches([request.metadata for request in prepared], max_rows=rows, max_requests=len(prepared))
    by_id = {request.metadata.request_id: request for request in prepared}
    return PreparedBatch(batch_plan, tuple(by_id[part.request_id] for part in batch_plan.request_slices))


def call(batch):
    torch.cuda.synchronize()
    start = time.perf_counter()
    values = runtime.execute(batch).values
    torch.cuda.synchronize()
    return values, (time.perf_counter() - start) * 1e3


def stage_split(batch):
    """Wall ms per stage with a CUDA sync around each, and model passes per call.

    normalize   runtime._normalize (padding to whole patches, request statistics, RevIN)
    decode      model.decode, summed over calls (prefill and every continuation, both heads)
    body        runtime._forecast_body, summed over requests
    output      body - normalize - decode (flip combination, quantile fixing, reverse RevIN, block concat)
    execute     total - body (key checks, concatenation, mask check, quantile stack)
    """
    stages = {'normalize': 0.0, 'decode': 0.0, 'body': 0.0}
    counts = {'body_calls': 0, 'decode_calls': 0, 'decode_rows': [], 'layer0_calls': 0}

    def timed(name, function, on_call=None):
        def wrapper(*args, **kwargs):
            if on_call is not None:
                on_call(*args)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = function(*args, **kwargs)
            torch.cuda.synchronize()
            stages[name] += (time.perf_counter() - start) * 1e3
            return result
        return wrapper

    def on_body(*_):
        counts['body_calls'] += 1

    def on_decode(horizon, inputs, masks):
        counts['decode_calls'] += 1
        counts['decode_rows'].append(inputs.shape[0])

    hook = runtime.model.stacked_xf[0].register_forward_hook(
        lambda *_: counts.__setitem__('layer0_calls', counts['layer0_calls'] + 1))
    runtime._normalize = timed('normalize', runtime._normalize)
    runtime._forecast_body = timed('body', runtime._forecast_body, on_body)
    runtime.model.decode = timed('decode', runtime.model.decode, on_decode)
    try:
        _, total = call(batch)
    finally:
        del runtime._normalize, runtime._forecast_body, runtime.model.decode
        hook.remove()
    stages['output'] = stages['body'] - stages['normalize'] - stages['decode']
    stages['execute'] = total - stages['body']
    stages['total'] = total
    stages.update(counts)
    stages['transformer_layers'] = len(runtime.model.stacked_xf)
    return stages


def profile(batch, calls=10):
    from torch.profiler import ProfilerActivity, profile as torch_profile

    with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(calls):
            runtime.execute(batch)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - start) * 1e3 / calls
    kernels = [event for event in trace.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    averages = trace.key_averages()
    launches = sum(item.count for item in averages if item.key in ('cudaLaunchKernel', 'cuLaunchKernel', 'cudaLaunchKernelExC'))
    rows = [{'op': item.key, 'count': item.count // calls, 'self_cpu_ms': item.self_cpu_time_total / 1e3 / calls}
            for item in averages if item.device_type != torch.autograd.DeviceType.CUDA]
    kernel_ms = sum(getattr(event, "self_device_time_total", None) or event.self_cuda_time_total for event in kernels) / 1e3 / calls
    return {'profiled_wall_ms': wall, 'kernels_per_call': len(kernels) / calls, 'launch_api_calls_per_call': launches / calls,
            'kernel_ms_per_call': kernel_ms, 'gpu_busy_fraction': kernel_ms / wall,
            'top_self_cpu': sorted(rows, key=lambda row: -row['self_cpu_ms'])[:15],
            'top_count': sorted(rows, key=lambda row: -row['count'])[:15]}


def graph_owner(kind, width, horizon, count, rows):
    from vtsfm.adapters.timesfm25.graph_config import FORECAST_GRAPH_SHAPE, FUSED_GRAPH_SHAPE
    from vtsfm.adapters.timesfm25.graph_serving import ServingFixedForecast

    if kind == 'serving':
        owner = ServingFixedForecast('dense-graph', FORECAST_GRAPH_SHAPE)
    elif kind == 'fused':
        owner = ServingFixedForecast('dense-graph', FUSED_GRAPH_SHAPE)
    else:
        # Off-envelope: one owner per case shape, one projection per single-row request and sign.
        owner = ServingFixedForecast('dense-graph', (count * rows, width, horizon))
        owner.request_rows = (rows,) * count
    return owner


# (graph owner kind or None, width, horizon, requests, rows per request)
plain = [(width, horizon, count, 1) for width, horizon in SHAPES for count in COUNTS]
if variant == 'graph':
    cases = [('adhoc', *shape) for shape in plain] + EXTRA_CASES
else:
    cases = [(None, *shape) for shape in plain] + [(None, *case[1:]) for case in EXTRA_CASES]

results = {'variant': variant, 'gpu': torch.cuda.get_device_name(0), 'cases': []}
for kind, width, horizon, count, rows in cases:
    case = {'width': width, 'horizon': horizon, 'requests': count, 'rows_per_request': rows}
    tag = f'{width}-{horizon}-{count}' if rows == 1 else f'{width}-{horizon}-b{rows}'
    if kind is not None:
        case['graph_kind'] = kind
    try:
        batch = plan(*requests(count, width, horizon, rows))
        if kind is not None:
            runtime.fixed_forecast = graph_owner(kind, width, horizon, count, rows)
            started = time.perf_counter()
            runtime.fixed_forecast.warm(runtime)
            case['capture_s'] = time.perf_counter() - started
            case['graph_shape'] = list(runtime.fixed_forecast.shape)
        values, case['first_call_ms'] = call(batch)
        call(batch)
        samples = [call(batch)[1] for _ in range(REPEATS)]
        case['median_ms'] = float(np.median(samples))
        case['samples_ms'] = samples
        if kind is not None:
            case['graph'] = runtime.fixed_forecast.snapshot()
            case['graph_replays'] = case['graph']['graph_replays']
            case['graph_fallbacks'] = case['graph']['fallbacks']
        torch.save(values.cpu(), os.path.join(out_dir, f'{variant}-{tag}.pt'))
        if variant == 'default':
            case['stages_ms'] = stage_split(batch)
            # Long calls launch tens of thousands of kernels; one profiled call keeps trace processing short.
            case['profile'] = profile(batch, calls=10 if case['median_ms'] < 100 else 1)
    except Exception as error:  # keep the other cases; record why this one failed
        case['error'] = f'{type(error).__name__}: {str(error)[:300]}'
    finally:
        if runtime.fixed_forecast is not None:
            runtime.fixed_forecast.close()
            runtime.fixed_forecast = None
    torch.cuda.empty_cache()
    results['cases'].append(case)
    brief = {k: v for k, v in case.items() if k not in ('samples_ms', 'profile', 'graph')}
    if 'profile' in case:
        brief.update({k: v for k, v in case['profile'].items() if not k.startswith('top')})
    print(json.dumps(brief, default=str), flush=True)
    with open(os.path.join(out_dir, f'floor-{variant}.json'), 'w') as stream:
        json.dump(results, stream, indent=1, default=str)
