"""Find where a Toto shared call's time goes at small shapes (follow-up to the #161 timing probe).

One variant per process, since the runtime reads its settings at construction:
  default      eager FP32, TF32 off, request split off, stride-aware unit scaling
  unitscale0   VTSFM_TOTO_FAST_UNIT_SCALING=0 (native autograd wrappers)
  compile      VTSFM_FORECAST_EXECUTION=compile (transformer core)
  whole        compile with VTSFM_TOTO_COMPILE_SCOPE=whole
  graph        the fixed-shape CUDA graph owner (TotoForecastGraph), captured per case

Requests go through TotoRuntime.execute on MetroPT windows, one row each. Per case: median of 10 CUDA-synced
calls after warmup (the first call is timed separately: compile or capture time). The default variant also
records a torch.profiler trace summary, a stage split and transformer layer calls per forecast. Outputs are
saved so `compare` can check each variant against default.

Run on an idle GPU in .venv-toto2 with PYTHONPATH=src:tests:.:
  python benchmarks/toto_floor_probe.py run OUT_DIR VARIANT data.npz
  python benchmarks/toto_floor_probe.py compare OUT_DIR
"""
import json
import os
import sys
import time

SHAPES = [(512, 96), (2048, 720)]
COUNTS = (1, 8)
REPEATS = 10


def compare(out_dir):
    import torch

    report = {}
    for name in sorted(os.listdir(out_dir)):
        if not name.endswith('.pt') or name.startswith('default-'):
            continue
        variant, case = name[:-3].split('-', 1)
        reference = torch.load(os.path.join(out_dir, f'default-{case}.pt'))
        values = torch.load(os.path.join(out_dir, name))
        report[f'{variant} {case}'] = {'bit_identical': torch.equal(values, reference),
                                       'max_abs': float((values - reference).abs().max())}
    print(json.dumps(report, indent=1))


if sys.argv[1] == 'compare':
    compare(sys.argv[2])
    sys.exit(0)

out_dir, variant, data_path = sys.argv[2], sys.argv[3], sys.argv[4]
os.environ.update(VTSFM_PRECISION='fp32', NVIDIA_TF32_OVERRIDE='0', VTSFM_TOTO_REQUEST_SPLIT='0',
                  VTSFM_FORECAST_EXECUTION='compile' if variant in ('compile', 'whole') else 'eager')
if variant == 'unitscale0':
    os.environ['VTSFM_TOTO_FAST_UNIT_SCALING'] = '0'
if variant == 'whole':
    os.environ['VTSFM_TOTO_COMPILE_SCOPE'] = 'whole'
if variant in ('compile', 'whole'):
    os.environ['TRITON_DEFAULT_FP_FUSION'] = '0'  # the CLI sets this for compiled forecasts

from pathlib import Path  # noqa: E402 (settings must be in the environment before the runtime loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
import torch  # noqa: E402

from test_toto_runtime import plan, prepare  # noqa: E402
from vtsfm.adapters.toto2 import runtime as toto_runtime  # noqa: E402
from vtsfm.adapters.toto2.runtime import TotoRuntime  # noqa: E402
from vtsfm.adapters.toto2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402

directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = TotoRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
runtime.model.cuda().eval()
print('variant', variant, 'tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0), flush=True)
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
    """Wall ms per stage with a CUDA sync around each, and transformer layer calls per forecast."""
    stages = {'inputs': 0.0, 'model.forecast': 0.0, 'output': 0.0}
    originals = runtime._forecast_inputs, runtime.model.forecast, toto_runtime._forecast_output

    def timed(name, function):
        def wrapper(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = function(*args, **kwargs)
            torch.cuda.synchronize()
            stages[name] += (time.perf_counter() - start) * 1e3
            return result
        return wrapper

    layer_calls = [0]
    hook = runtime.model.transformer.layers[0].register_forward_hook(lambda *_: layer_calls.__setitem__(0, layer_calls[0] + 1))
    runtime._forecast_inputs = timed('inputs', originals[0])
    runtime.model.forecast = timed('model.forecast', originals[1])
    toto_runtime._forecast_output = timed('output', originals[2])
    try:
        _, total = call(batch)
    finally:
        del runtime._forecast_inputs, runtime.model.forecast
        toto_runtime._forecast_output = originals[2]
        hook.remove()
    stages['total'] = total
    stages['layer0_calls'] = layer_calls[0]
    stages['transformer_layers'] = len(runtime.model.transformer.layers)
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


results = {'variant': variant, 'gpu': torch.cuda.get_device_name(0), 'cases': []}
for width, horizon in SHAPES:
    for count in COUNTS:
        case = {'width': width, 'horizon': horizon, 'requests': count}
        try:
            batch = plan(*requests(count, width, horizon))
            if variant == 'graph':
                from vtsfm.adapters.toto2.graph_serving import TotoForecastGraph

                runtime.fixed_forecast = TotoForecastGraph((count, width, horizon))
                started = time.perf_counter()
                runtime.fixed_forecast.warm(runtime)
                case['capture_s'] = time.perf_counter() - started
            values, case['first_call_ms'] = call(batch)
            call(batch)
            samples = [call(batch)[1] for _ in range(REPEATS)]
            case['median_ms'] = float(np.median(samples))
            case['samples_ms'] = samples
            if variant == 'graph':
                case['graph'] = runtime.fixed_forecast.snapshot()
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
