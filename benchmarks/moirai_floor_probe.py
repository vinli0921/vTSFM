"""Find where a Moirai call's time goes at small shapes (the Moirai counterpart of toto_floor_probe.py).

One variant per process, since the runtime reads its settings at construction:
  default      eager FP32, TF32 off, univariate attention (the eager FP32 default), no request split
  graph        the whole-forecast CUDA graph owner (MoiraiForecastGraph), captured per case

Requests go through MoiraiRuntime.execute on MetroPT windows, one row each, all nine quantiles. Per case:
median of 10 CUDA-synced calls after warmup (the first call is timed separately). The default variant also
records a torch.profiler trace summary, a stage split and the number of Moirai2Module passes per call (the
decoder runs one pass per 64-step round). Outputs are saved so `compare` can check each variant against default.

MoiraiForecastGraph captures only fixed geometries (spec.GRAPH_SHAPES), none of which is in SHAPES below:
  fixed  (5, 512, 96)                 five single-row requests in one call
  fused  (1..4, 2048, 96)             one to four single-row requests in one call
The graph variant runs those (fixed: 5 requests; fused: 1 and 4 requests), and the default variant runs the
same geometries eagerly as the compare reference. capture_s covers every shape of the owner's mode (fused
captures four graphs). The probe calls execute() directly, so it skips the serving-side checks of
VTSFM_MOIRAI_FORECAST_GRAPH (worker slots, batch rows, admission).

Run on an idle GPU in .venv-moirai2 with PYTHONPATH=src:tests:.:
  python benchmarks/moirai_floor_probe.py run OUT_DIR VARIANT data.npz
  python benchmarks/moirai_floor_probe.py compare OUT_DIR
"""
import json
import os
import sys
import time

SHAPES = [(512, 96), (2048, 720)]
COUNTS = (1, 8)
REPEATS = 10
# (owner mode, width, horizon, single-row requests) for the graph owner's native geometries.
GRAPH_CASES = [('fixed', 512, 96, 5), ('fused', 2048, 96, 1), ('fused', 2048, 96, 4)]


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
if variant not in ('default', 'graph'):
    raise SystemExit(f'unknown variant {variant!r}')
os.environ.update(VTSFM_PRECISION='fp32', NVIDIA_TF32_OVERRIDE='0', VTSFM_FORECAST_EXECUTION='eager')

from pathlib import Path  # noqa: E402 (settings must be in the environment before the runtime loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from uni2ts.model.moirai2 import Moirai2Module  # noqa: E402

from test_moirai_runtime import plan, prepare  # noqa: E402
from vtsfm.adapters.moirai2.runtime import MoiraiRuntime  # noqa: E402
from vtsfm.adapters.moirai2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402

directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = MoiraiRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(Moirai2Module.from_pretrained(directory).state_dict(), strict=True)
runtime.model.to(device='cuda', dtype=torch.float32).eval()
print('variant', variant, 'attention', runtime.attention_mode, 'precision', runtime.precision,
      'split', runtime.request_split is not None, 'tf32', torch.backends.cuda.matmul.allow_tf32,
      torch.cuda.get_device_name(0), flush=True)
if variant == 'graph':
    print('note: MoiraiForecastGraph captures only fixed (5, 512, 96) and fused (1..4, 2048, 96); running',
          [f'{mode} {count}x{width}/{horizon}' for mode, width, horizon, count in GRAPH_CASES],
          'and skipping SHAPES', SHAPES, flush=True)
histories = np.asarray(np.load(data_path)['series'], dtype=np.float64)
device = torch.device('cuda')


def requests(count, width, horizon):
    out = []
    for index in range(count):
        channel = index % histories.shape[0]
        start = (index * 389 + 97) % (histories.shape[1] - width)
        out.append(prepare(None, f'r{index}', [histories[channel, start:start + width].tolist()], horizon, device=device))
    return out


def call(batch):
    torch.cuda.synchronize()
    start = time.perf_counter()
    values = runtime.execute(batch).values
    torch.cuda.synchronize()
    return values, (time.perf_counter() - start) * 1e3


def stage_split(batch):
    """Wall ms per stage with a CUDA sync around each, and Moirai2Module passes per call.

    convert      runner._convert (patching, scaling, IDs), if Moirai2Forecast.forward calls it
    module       every Moirai2Module forward (one per 64-step round), summed
    forecast     runtime._forecast: the whole Moirai2Forecast.forward plus the output clone
    recursion    forecast - convert - module (quantile recursion between passes, cropping, clone)
    execute      total - forecast (key checks, concatenation, mask check, channel selection)
    """
    stages = {'convert': 0.0, 'module': 0.0, 'forecast': 0.0}

    def timed(name, function):
        def wrapper(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = function(*args, **kwargs)
            torch.cuda.synchronize()
            stages[name] += (time.perf_counter() - start) * 1e3
            return result
        return wrapper

    # The warmed call left this shape's runner in the cache; patch that instance only.
    runner = runtime._cached_runner[1]
    module_start = [0.0]
    counts = {'module_calls': 0, 'layer0_calls': 0}

    def before(*_):
        torch.cuda.synchronize()
        module_start[0] = time.perf_counter()

    def after(*_):
        torch.cuda.synchronize()
        stages['module'] += (time.perf_counter() - module_start[0]) * 1e3
        counts['module_calls'] += 1

    hooks = [runtime.model.register_forward_pre_hook(before), runtime.model.register_forward_hook(after),
             runtime.model.encoder.layers[0].register_forward_hook(
                 lambda *_: counts.__setitem__('layer0_calls', counts['layer0_calls'] + 1))]
    runner._convert = timed('convert', runner._convert)
    runtime._forecast = timed('forecast', runtime._forecast)
    try:
        _, total = call(batch)
    finally:
        del runner._convert, runtime._forecast
        for hook in hooks:
            hook.remove()
    stages['recursion'] = stages['forecast'] - stages['convert'] - stages['module']
    stages['execute'] = total - stages['forecast']
    stages['total'] = total
    stages.update(counts)
    stages['encoder_layers'] = len(runtime.model.encoder.layers)
    stages['predict_tokens_per_pass'] = runtime.model.num_predict_token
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


# (graph owner mode or None, width, horizon, requests)
if variant == 'graph':
    cases = GRAPH_CASES
else:
    cases = [(None, width, horizon, count) for width, horizon in SHAPES for count in COUNTS]
    cases += [(None, width, horizon, count) for _, width, horizon, count in GRAPH_CASES]

results = {'variant': variant, 'gpu': torch.cuda.get_device_name(0), 'cases': []}
for mode, width, horizon, count in cases:
    case = {'width': width, 'horizon': horizon, 'requests': count}
    if mode is not None:
        case['graph_mode'] = mode
    try:
        batch = plan(*requests(count, width, horizon))
        if mode is not None:
            from vtsfm.adapters.moirai2.forecast_graph import MoiraiForecastGraph

            runtime.fixed_forecast = MoiraiForecastGraph(mode=mode)
            started = time.perf_counter()
            runtime.fixed_forecast.warm(runtime)
            case['capture_s'] = time.perf_counter() - started
        values, case['first_call_ms'] = call(batch)
        call(batch)
        samples = [call(batch)[1] for _ in range(REPEATS)]
        case['median_ms'] = float(np.median(samples))
        case['samples_ms'] = samples
        if mode is not None:
            case['graph'] = runtime.fixed_forecast.snapshot()
            case['graph_replays'] = case['graph']['graph_replays']
            case['graph_fallbacks'] = case['graph']['fallbacks']
        torch.save(values.cpu(), os.path.join(out_dir, f'{variant}-{width}-{horizon}-{count}.pt'))
        if variant == 'default':
            case['stages_ms'] = stage_split(batch)
            case['profile'] = profile(batch)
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
    print(json.dumps(brief), flush=True)
    with open(os.path.join(out_dir, f'floor-{variant}.json'), 'w') as stream:
        json.dump(results, stream, indent=1)
