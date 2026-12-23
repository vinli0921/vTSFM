"""Probe #151: where does a Moirai row's FP32 forecast start to differ when it shares a call with other rows?

Loads the vTSFM Moirai runtime with the real checkpoint (FP32, TF32 off), forecasts each row alone and in
same-shape calls of 2 and 8 rows, and reports the worst difference per 64-step block (rtol = atol = 1e-4).
For the first shape it then hooks every submodule, records its output on every model call (Moirai calls the
model once per 64-step block, feeding nine quantile paths back in), and compares row 0 of the 2-row call with
the 1-row call to find the first call and module that differ.

Run on an idle GPU in .venv-moirai2 with PYTHONPATH=src:tests:.:
  python moirai_multirow_probe.py out.json
"""
import json
import os
import sys

out_path = sys.argv[1]
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ.setdefault('VTSFM_FORECAST_EXECUTION', 'eager')

from pathlib import Path  # noqa: E402 (TF32 env must be set before Torch loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from uni2ts.model.moirai2 import Moirai2Module  # noqa: E402

from vtsfm.adapters.moirai2.runtime import MoiraiRuntime  # noqa: E402
from vtsfm.adapters.moirai2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402

SHAPES = [(128, 1024), (512, 1024), (2048, 1024)]
ROWS = (2, 8)
BLOCK = 64

directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = MoiraiRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(Moirai2Module.from_pretrained(directory).state_dict(), strict=True)
runtime.model.to(device='cuda', dtype=torch.float32).eval()
print('precision', runtime.precision,
      'tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0), flush=True)


def series(index, length):
    rng = np.random.default_rng(2000 + index)
    t = np.arange(length, dtype=np.float64)
    values = (index % 5) + 0.01 * t + np.sin(2 * np.pi * t / (24 + index % 13)) + rng.normal(0, 0.1, length)
    return torch.as_tensor(values, dtype=torch.float32, device='cuda')


def blocks(candidate, reference):
    """Worst |error| / allowed error per 64-step block; above 1 fails."""
    ratio = (candidate - reference).abs() / (1e-4 + 1e-4 * reference.abs())
    ratio = ratio.reshape(-1, ratio.shape[-1]).amax(dim=0)
    return [round(float(ratio[i:i + BLOCK].max()), 4) for i in range(0, ratio.shape[0], BLOCK)]


results = {'gpu': torch.cuda.get_device_name(0), 'capability': list(torch.cuda.get_device_capability(0)), 'shapes': []}
for width, horizon in SHAPES:
    rows = [series(i, width) for i in range(max(ROWS))]
    with torch.inference_mode():
        alone = [runtime.forecast(row[None], horizon)[0] for row in rows]
        repeat = runtime.forecast(rows[0][None], horizon)[0]
        entry = {'width': width, 'horizon': horizon, 'alone_repeat_max_abs': float((repeat - alone[0]).abs().max()),
                 'fused': []}
        for count in ROWS:
            fused = runtime.forecast(torch.stack(rows[:count]), horizon)
            per_row = [blocks(fused[i], alone[i]) for i in range(count)]
            worst = [max(r[b] for r in per_row) for b in range(len(per_row[0]))]
            first = next((b * BLOCK + 1 for b, value in enumerate(worst) if value > 1), None)
            entry['fused'].append({'rows': count, 'max_abs': max(float((fused[i] - alone[i]).abs().max()) for i in range(count)),
                                   'rows_failing': sum(max(r) > 1 for r in per_row), 'worst_ratio_per_block': worst,
                                   'first_failing_block_start': first})
    results['shapes'].append(entry)
    print(json.dumps(entry), flush=True)

# Hook every module and keep its output on every call, for a 1-row and a 2-row call of the first shape.
width, horizon = SHAPES[0]
rows = [series(i, width) for i in range(2)]
calls = {}


def hook(name):
    def record(module, args, output):
        value = output[0] if isinstance(output, (tuple, list)) else output
        if isinstance(value, torch.Tensor) and value.dim() > 0 and value.is_floating_point():
            calls.setdefault(name, []).append(value.detach().float().clone())
    return record


handles = [module.register_forward_hook(hook(name)) for name, module in runtime.model.named_modules() if name]
traces = []
with torch.inference_mode():
    for batch in (rows[0][None], torch.stack(rows)):
        calls = {}
        runtime.forecast(batch, horizon)
        traces.append(calls)
for handle in handles:
    handle.remove()
alone_trace, fused_trace = traces
order = list(alone_trace)  # first-call order of modules
per_call = []
skipped = set()
for call in range(max(len(v) for v in alone_trace.values())):
    row = []
    for name in order:
        if call >= len(alone_trace[name]) or call >= len(fused_trace.get(name, [])):
            continue
        a, f = alone_trace[name][call], fused_trace[name][call]
        if f.shape[0] != 2 * a.shape[0] or f.shape[1:] != a.shape[1:]:
            skipped.add(f'{name} {list(a.shape)} vs {list(f.shape)}')
            continue
        # The 1-row call's leading dim holds row 0's paths; the 2-row call stacks row 0 then row 1.
        row.append((name, list(a.shape), float((f[:a.shape[0]] - a).abs().max())))
    first = next((item for item in row if item[2] > 0), None)
    per_call.append({'call': call, 'modules': len(row), 'first_with_difference': first,
                     'largest': max(row, key=lambda item: item[2]) if row else None})
results['per_call'] = per_call
results['skipped_shapes'] = sorted(skipped)[:40]
results['first_call_modules'] = [{'module': n, 'shape': s, 'row0_max_abs': d} for n, s, d in
                                 [(name, list(alone_trace[name][0].shape),
                                   float((fused_trace[name][0][:alone_trace[name][0].shape[0]] - alone_trace[name][0]).abs().max()))
                                  for name in order if fused_trace.get(name)
                                  and fused_trace[name][0].shape[0] == 2 * alone_trace[name][0].shape[0]
                                  and fused_trace[name][0].shape[1:] == alone_trace[name][0].shape[1:]]]
for item in per_call:
    print(json.dumps(item), flush=True)
print('skipped (row layout not leading-dim):', len(skipped), sorted(skipped)[:10], flush=True)
for layer in results['first_call_modules'][:60]:
    print(f"  {layer['module']:<55} {str(layer['shape']):<22} {layer['row0_max_abs']:.3e}")
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
