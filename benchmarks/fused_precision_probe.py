"""Probe #145: does a Toto row's forecast change when it shares a call with other rows?

Runs the vTSFM Toto runtime in one precision (fp32, tf32 or bf16, from argv) and, for a few shapes,
compares each row forecast alone against the same row in fused calls of 2, 4, 8 and 16 rows
(rtol = atol = 1e-4). For the first shape and the 2-row call it also hooks every submodule and reports
the largest row-0 difference in each module's output on the first model call, to show where the
difference first appears.

Run on an idle GPU in .venv-toto2 with PYTHONPATH=src:tests:.:
  python fused_precision_probe.py out.json tf32 [math|efficient|flash|cudnn]
"""
import json
import os
import sys

out_path, precision = sys.argv[1], sys.argv[2]
# Optional third argument: restrict scaled_dot_product_attention to one backend (math, efficient, flash, cudnn).
sdpa = sys.argv[3] if len(sys.argv) > 3 else None
os.environ['VTSFM_PRECISION'] = precision
# NVIDIA_TF32_OVERRIDE=0 would force TF32 off in cuBLAS; keep it only for the FP32 control.
if precision == 'fp32':
    os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
else:
    os.environ.pop('NVIDIA_TF32_OVERRIDE', None)
os.environ.setdefault('VTSFM_FORECAST_EXECUTION', 'eager')

from pathlib import Path  # noqa: E402 (precision env must be set before Torch loads)

from huggingface_hub import snapshot_download  # noqa: E402 (precision env must be set before Torch loads)
import numpy as np  # noqa: E402 (precision env must be set before Torch loads)
from safetensors.torch import load_file  # noqa: E402 (precision env must be set before Torch loads)
import torch  # noqa: E402 (precision env must be set before Torch loads)

from vtsfm.adapters.toto2.runtime import TotoRuntime  # noqa: E402 (precision env must be set before Torch loads)
from vtsfm.adapters.toto2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402 (precision env must be set before Torch loads)

SHAPES = [(64, 769), (512, 96), (2048, 96), (8192, 1024)]
ROWS = (2, 4, 8, 16)

directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = TotoRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
runtime.model.cuda().eval()
if sdpa is not None:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend = {'math': SDPBackend.MATH, 'efficient': SDPBackend.EFFICIENT_ATTENTION,
               'flash': SDPBackend.FLASH_ATTENTION, 'cudnn': SDPBackend.CUDNN_ATTENTION}[sdpa]
    sdpa_kernel(backend).__enter__()  # for the whole process
print('sdpa', sdpa, 'precision', runtime.precision, 'tf32 matmul', torch.backends.cuda.matmul.allow_tf32,
      'gpu', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)


def series(index, length):
    rng = np.random.default_rng(1000 + index)
    t = np.arange(length, dtype=np.float64)
    level = 0.0 if index % 3 == 0 else 5.0 + index % 7
    values = level + np.cumsum(rng.normal(0, 0.05, length)) + np.sin(t / (5 + index % 11)) + rng.normal(0, 0.1, length)
    return torch.as_tensor(values, dtype=torch.float32, device='cuda')


def compare(candidate, reference):
    err = (candidate - reference).abs()
    bad = ~(err <= 1e-4 + 1e-4 * reference.abs())
    # candidate and reference are [quantiles, horizon]; report the first horizon step outside the gate.
    steps = torch.nonzero(bad.reshape(-1, bad.shape[-1]).any(dim=0)).flatten()
    return {'max_abs': float(err.max()), 'max_rel': float((err / reference.abs().clamp_min(1e-12)).max()),
            'fails': int(bad.sum()), 'first_failing_step': int(steps[0]) if len(steps) else None}


results = {'precision': precision, 'sdpa': sdpa, 'gpu': torch.cuda.get_device_name(0),
           'capability': list(torch.cuda.get_device_capability(0)), 'shapes': []}
for width, horizon in SHAPES:
    rows = [series(i, width) for i in range(max(ROWS))]
    with torch.inference_mode():
        alone = [runtime.forecast(row[None], horizon)[0] for row in rows]
        repeat = runtime.forecast(rows[0][None], horizon)[0]
        entry = {'width': width, 'horizon': horizon, 'alone_repeat_max_abs': float((repeat - alone[0]).abs().max()), 'fused': []}
        for count in ROWS:
            fused = runtime.forecast(torch.stack(rows[:count]), horizon)
            per_row = [compare(fused[i], alone[i]) for i in range(count)]
            entry['fused'].append({'rows': count, 'max_abs': max(r['max_abs'] for r in per_row),
                                   'rows_failing': sum(r['fails'] > 0 for r in per_row),
                                   'first_failing_step': min((r['first_failing_step'] for r in per_row
                                                              if r['first_failing_step'] is not None), default=None)})
    results['shapes'].append(entry)
    print(json.dumps(entry), flush=True)

# Where does the 2-row difference first appear? Record each module's output on the first model call.
width, horizon = SHAPES[0]
rows = [series(i, width) for i in range(2)]
captured = {}


def hook(name):
    def record(module, args, output):
        if name in captured[-1]:
            return  # keep the first call only
        value = output[0] if isinstance(output, (tuple, list)) else output
        if isinstance(value, torch.Tensor) and value.dim() > 0:
            captured[-1][name] = value.detach().float().clone()
    return record


def pre_hook(name):
    def record(module, args):
        key = name + ' (input)'
        if key not in captured[-1] and args and isinstance(args[0], torch.Tensor):
            captured[-1][key] = args[0].detach().float().clone()
    return record


# Inputs of linear layers too, to tell a GEMM difference from one in the op before it (e.g. attention).
handles = [module.register_forward_pre_hook(pre_hook(name)) for name, module in runtime.model.named_modules()
           if isinstance(module, torch.nn.Linear)]
handles += [module.register_forward_hook(hook(name)) for name, module in runtime.model.named_modules() if name]
traces = []
with torch.inference_mode():
    for batch in (rows[0][None], torch.stack(rows)):
        captured = [{}]
        runtime.forecast(batch, horizon)
        traces.append(captured[-1])
for handle in handles:
    handle.remove()
alone_trace, fused_trace = traces
layers = []
for name, value in alone_trace.items():
    other = fused_trace.get(name)
    if other is None or other.shape[1:] != value.shape[1:] or other.shape[0] != 2 * value.shape[0]:
        continue
    diff = float((other[:value.shape[0]] - value).abs().max())
    layers.append({'module': name, 'shape': list(value.shape), 'row0_max_abs': diff})
results['first_call_modules'] = layers
first = next((layer for layer in layers if layer['row0_max_abs'] > 0), None)
results['first_module_with_difference'] = first
print('modules compared', len(layers), 'first with a difference:', first, flush=True)
for layer in layers[:80]:
    print(f"  {layer['module']:<60} {str(layer['shape']):<24} {layer['row0_max_abs']:.3e}")
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
