"""Probe #145: does a per-request split of Toto's linear layers remove its TF32/BF16 batching drift?

Wraps the vTSFM Toto runtime's nn.Linear layers with RequestSplitLinear (the Moirai experiment, #151) and,
for real MetroPT windows, compares each request forecast alone against the same request in a shared call
of 2 and 8 same-shape requests at rtol = atol = 1e-4, with the split off and on. One precision per process
(fp32, tf32 or bf16, from argv), because the runtime reads VTSFM_PRECISION at construction. Also times one
shared call with the split off and on against the same requests run one at a time, and, if the split-on
2-request call still differs, reports the first module whose output differs on the first model call.

Run on an idle GPU in .venv-toto2 with PYTHONPATH=src:tests:.:
  python benchmarks/toto_request_split_probe.py out.json tf32 ~/vtsfm/issue52/metropt/data.npz
"""
import json
import os
import sys
import time

out_path, precision, data_path = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ['VTSFM_PRECISION'] = precision
# NVIDIA_TF32_OVERRIDE=0 would force TF32 off in cuBLAS; keep it only for the FP32 control.
if precision == 'fp32':
    os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
else:
    os.environ.pop('NVIDIA_TF32_OVERRIDE', None)
os.environ.setdefault('VTSFM_FORECAST_EXECUTION', 'eager')

from pathlib import Path  # noqa: E402 (precision env must be set before Torch loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
import torch  # noqa: E402

from vtsfm.adapters.request_split import RequestSplitLinear  # noqa: E402
from vtsfm.adapters.toto2.runtime import TotoRuntime  # noqa: E402
from vtsfm.adapters.toto2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402

SHAPES = [(512, 64), (512, 720), (2048, 64), (2048, 720)]
COUNTS = (2, 8)
TIMING_REPEATS = 5

directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = TotoRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
runtime.model.cuda().eval()
split = RequestSplitLinear(runtime.model)
print('precision', runtime.precision, 'tf32 matmul', torch.backends.cuda.matmul.allow_tf32, 'wrapped linears', split.wrapped,
      'gpu', torch.cuda.get_device_name(0), flush=True)

data = np.load(data_path)
histories = np.asarray(data['series'], dtype=np.float64)


def window(index, width):
    """A real MetroPT history window, spread over the 7 channels and the timeline."""
    channel = index % histories.shape[0]
    start = (index * 389 + 97) % (histories.shape[1] - width)
    return torch.as_tensor(histories[channel, start:start + width], dtype=torch.float32, device='cuda')


def shared(rows, horizon, on):
    batch = torch.stack(rows)
    if not on:
        return runtime.forecast(batch, horizon)
    with split.rows([1] * len(rows)):
        return runtime.forecast(batch, horizon)


def compare(candidate, reference):
    err = (candidate.float() - reference.float()).abs()
    bad = ~(err <= 1e-4 + 1e-4 * reference.float().abs())
    steps = torch.nonzero(bad.reshape(-1, bad.shape[-1]).any(dim=0)).flatten()
    return float(err.max()), bool(bad.any()), int(steps[0]) + 1 if len(steps) else None, torch.equal(candidate, reference)


def timed(fn):
    samples = []
    for _ in range(TIMING_REPEATS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


results = {'precision': precision, 'gpu': torch.cuda.get_device_name(0), 'wrapped_linears': split.wrapped, 'cases': []}
with torch.inference_mode():
    for width, horizon in SHAPES:
        for count in COUNTS:
            rows = [window(i, width) for i in range(count)]
            alone = [runtime.forecast(row[None], horizon)[0] for row in rows]
            for on in (False, True):
                fused = shared(rows, horizon, on)
                checks = [compare(fused[i], alone[i]) for i in range(count)]
                case = {'width': width, 'horizon': horizon, 'requests': count, 'split': on,
                        'max_abs': max(c[0] for c in checks), 'requests_failing': sum(c[1] for c in checks),
                        'first_failing_step': min((c[2] for c in checks if c[2] is not None), default=None),
                        'bit_identical': all(c[3] for c in checks)}
                case['passed'] = case['requests_failing'] == 0
                results['cases'].append(case)
                print(json.dumps(case), flush=True)
            # Warm, then time shared off, shared on and the same requests one at a time.
            shared(rows, horizon, True)
            timing = {'width': width, 'horizon': horizon, 'requests': count,
                      'shared_off_s': timed(lambda: shared(rows, horizon, False)),
                      'shared_on_s': timed(lambda: shared(rows, horizon, True)),
                      'solo_total_s': timed(lambda: [runtime.forecast(row[None], horizon) for row in rows])}
            results.setdefault('timing', []).append(timing)
            print('timing', json.dumps(timing), flush=True)

# Where does a split-on 2-request call first differ from the request alone? First model call only.
failing = [c for c in results['cases'] if c['split'] and c['requests'] == 2 and not c['bit_identical']]
if failing:
    width, horizon = failing[0]['width'], failing[0]['horizon']
    rows = [window(i, width) for i in range(2)]
    captured = [{}]

    def hook(name):
        def record(module, args, output):
            value = output[0] if isinstance(output, (tuple, list)) else output
            if name not in captured[-1] and isinstance(value, torch.Tensor) and value.dim() > 0:
                captured[-1][name] = value.detach().float().clone()
        return record

    def pre_hook(name):
        def record(module, args):
            key = name + ' (input)'
            if key not in captured[-1] and args and isinstance(args[0], torch.Tensor):
                captured[-1][key] = args[0].detach().float().clone()
        return record

    handles = [module.register_forward_pre_hook(pre_hook(name)) for name, module in runtime.model.named_modules()
               if isinstance(module, torch.nn.Linear)]
    handles += [module.register_forward_hook(hook(name)) for name, module in runtime.model.named_modules() if name]
    traces = []
    with torch.inference_mode():
        for batch_rows in ([rows[0]], rows):
            captured = [{}]
            shared(batch_rows, horizon, True) if len(batch_rows) > 1 else runtime.forecast(batch_rows[0][None], horizon)
            traces.append(captured[-1])
    for handle in handles:
        handle.remove()
    alone_trace, fused_trace = traces
    layers = []
    for name, value in alone_trace.items():
        other = fused_trace.get(name)
        if other is None or other.shape[1:] != value.shape[1:] or other.shape[0] != 2 * value.shape[0]:
            continue
        layers.append({'module': name, 'shape': list(value.shape),
                       'row0_max_abs': float((other[:value.shape[0]] - value).abs().max())})
    results['diagnosed_case'] = {'width': width, 'horizon': horizon}
    results['first_call_modules'] = layers
    results['first_module_with_difference'] = next((layer for layer in layers if layer['row0_max_abs'] > 0), None)
    print('diagnosed', width, horizon, 'modules compared', len(layers), 'first with a difference:',
          results['first_module_with_difference'], flush=True)
    for layer in layers[:60]:
        print(f"  {layer['module']:<60} {str(layer['shape']):<24} {layer['row0_max_abs']:.3e}")
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
