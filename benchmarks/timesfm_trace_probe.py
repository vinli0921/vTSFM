"""Native probe: can TimesFM requests with different Azure-trace shapes share one call within 1e-4?

Candidate rule: requests share a call when their histories pad to the same number of 32-point patches
and their horizons end in the same 128-step output block. TimesFM already left-pads every history with
masked zeros to the next patch, so a shorter member padded (masked) to the widest member's width gets
the same patched tensor, padding mask and normalization statistics as when it runs alone. The open
question is whether the batched call (split-linear layout: projections keep each request's own rows,
attention runs on all rows) and the longer horizon keep each row within 1e-4 of its native forecast.

For every group of trace shapes that the rule would put in one call (windows of 16 consecutive rows,
as a 16-slot server would see them), it runs:
  fused  = vTSFM runtime, one split-linear call at the widest history and longest horizon, rows cropped;
  native = the pinned official TimesFM forecast, one series at a time at its own shape.
It also records vTSFM's own single-request forecast against native, and fused vs single-call timing.

Run on an idle A100 in .venv-timesfm25 with PYTHONPATH=src:tests:. (FP32, TF32 off):
  python timesfm_trace_probe.py out.json AzureLLMInferenceTrace_conv.csv [rows=300] [window=16]
"""
import json
import os
import sys
import time

os.environ.setdefault('VTSFM_PRECISION', 'fp32')
os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')

import csv
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
from safetensors.torch import load_file
import torch

from model_integration_support import NativeForecaster, QUANTILES
from vtsfm.adapters.timesfm25.runtime import TimesFMRuntime
from vtsfm.adapters.timesfm25.spec import MODEL_ID, MODEL_REVISION

out_path, trace_path = sys.argv[1], sys.argv[2]
count = int(sys.argv[3]) if len(sys.argv) > 3 else 300
window = int(sys.argv[4]) if len(sys.argv) > 4 else 16
PATCH, BLOCK = 32, 128

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision('highest')

with open(trace_path) as stream:
    shapes = [(min(max(int(r['ContextTokens']), 64), 4096), min(max(int(r['GeneratedTokens']), 1), 1024))
              for r in csv.DictReader(stream)][:count]


def series(index, length):
    # Deterministic, non-stationary, positive and signed variants; no data download needed.
    rng = np.random.default_rng(index)
    t = np.arange(length, dtype=np.float64)
    level = 0.0 if index % 3 == 0 else 5.0 + index % 7
    walk = np.cumsum(rng.normal(0, 0.05, length))
    values = level + walk + np.sin(t / (5 + index % 11)) + 0.3 * np.cos(t / (17 + index % 5)) + rng.normal(0, 0.1, length)
    return values.astype(np.float32)


# TimesFMRuntime builds the architecture only; the serving worker loads the weights. Load the
# pinned checkpoint and move the model to the GPU, as benchmarks/timesfm_full_graph.py does.
runtime = TimesFMRuntime({})
checkpoint = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors'])
runtime.model.load_state_dict(load_file(str(Path(checkpoint) / 'model.safetensors')))
runtime.model.cuda().float().eval()
assert runtime.precision == 'fp32', runtime.precision
assert runtime.flip_layout == 'split-linear' and runtime._split_linear_rows is not None, runtime.flip_layout
native = NativeForecaster('timesfm25')
device = next(runtime.model.parameters()).device


def native_forecast(history, horizon):
    data = {'inputs': [{'target': history.tolist()}],
            'parameters': {'prediction_length': horizon, 'quantile_levels': list(QUANTILES)}}
    return np.asarray(native.predict_array(data))[0]


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, time.perf_counter() - start


def compare(candidate, reference):
    err = np.abs(candidate - reference)
    ok = err <= 1e-4 + 1e-4 * np.abs(reference)
    bad = np.argwhere(~ok)
    return {'pass': bool(ok.all()), 'max_abs': float(err.max()),
            'max_rel': float((err / np.maximum(np.abs(reference), 1e-12)).max()),
            'first_failing_step': int(bad[:, -1].min()) if len(bad) else None}


groups = []
for start in range(0, len(shapes) - window + 1, window):
    buckets = {}
    for index in range(start, start + window):
        length, horizon = shapes[index]
        buckets.setdefault((-(-length // PATCH), -(-horizon // BLOCK)), []).append(index)
    groups.extend(members for members in buckets.values() if len(members) > 1)

results = {'rows': count, 'window': window, 'patch': PATCH, 'block': BLOCK,
           'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(device), 'groups': []}
# Warm both paths once so timing excludes first-call setup.
with torch.inference_mode():
    warm = torch.as_tensor(series(0, 512), device=device)[None]
    runtime.forecast(warm, 128)
    with runtime.split_linear((1, 1)):
        runtime._forecast_body(warm.repeat(2, 1), torch.ones(2, 512, dtype=torch.bool, device=device), 128)

for members in groups:
    histories = [series(index, shapes[index][0]) for index in members]
    horizons = [shapes[index][1] for index in members]
    width, run_horizon = max(map(len, histories)), max(horizons)
    context = torch.full((len(members), width), float('nan'), device=device)
    for row, history in zip(context, histories):
        row[width - len(history):] = torch.as_tensor(history, device=device)
    observed = torch.isfinite(context)
    with torch.inference_mode():
        with runtime.split_linear((1,) * len(members)):
            fused, fused_s = timed(lambda: runtime._forecast_body(
                context.masked_fill(~observed, 0), observed, run_horizon).cpu().numpy())
        singles, single_s = [], 0.0
        for history, horizon in zip(histories, horizons):
            value, seconds = timed(lambda: runtime.forecast(
                torch.as_tensor(history, device=device)[None], horizon)[0].cpu().numpy())
            singles.append(value)
            single_s += seconds
    entry = {'members': [list(shapes[index]) for index in members], 'width': width, 'run_horizon': run_horizon,
             'fused_ms': fused_s * 1e3, 'singles_ms': single_s * 1e3, 'rows': []}
    for row, (history, horizon, single) in enumerate(zip(histories, horizons, singles)):
        reference = native_forecast(history, horizon)
        entry['rows'].append({'shape': [len(history), horizon],
                              'fused_vs_native': compare(fused[row][:, :horizon], reference),
                              'single_vs_native': compare(single, reference)})
    entry['pass'] = all(row['fused_vs_native']['pass'] for row in entry['rows'])
    results['groups'].append(entry)
    print(f"{entry['members']} pass={entry['pass']} max_abs="
          f"{max(r['fused_vs_native']['max_abs'] for r in entry['rows']):.2e} "
          f"fused {entry['fused_ms']:.0f} ms vs singles {entry['singles_ms']:.0f} ms", flush=True)

rows = [row for group in results['groups'] for row in group['rows']]
results['summary'] = {
    'groups': len(results['groups']), 'fused_rows': len(rows), 'trace_rows': count,
    'groups_failing': sum(not group['pass'] for group in results['groups']),
    'rows_failing_fused': sum(not row['fused_vs_native']['pass'] for row in rows),
    'rows_failing_single': sum(not row['single_vs_native']['pass'] for row in rows),
    'max_abs_fused': max((row['fused_vs_native']['max_abs'] for row in rows), default=None),
    'fused_ms_total': sum(group['fused_ms'] for group in results['groups']),
    'singles_ms_total': sum(group['singles_ms'] for group in results['groups']),
}
print(json.dumps(results['summary'], indent=1))
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
