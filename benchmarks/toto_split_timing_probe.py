"""Time Toto shared calls by precision with and without the per-request linear split (#145, PR #161).

One precision and split setting per process (the runtime reads VTSFM_PRECISION and VTSFM_TOTO_REQUEST_SPLIT at
construction). Requests go through TotoRuntime.execute with the test helpers' PreparedBatch, one row each, on
real MetroPT windows. For each shape and call size: median of 5 CUDA-synchronized calls after one warmup, and the
allocator peak of one call above the memory held before it. With the split on, one 8-request call per shape is
also compared with each request executed alone (bit-identity).

Run on an idle GPU in .venv-toto2 with PYTHONPATH=src:tests:.:
  python benchmarks/toto_split_timing_probe.py out.json tf32 on ~/vtsfm/issue52/metropt/data.npz
"""
import json
import os
import sys
import time

out_path, precision, split, data_path = sys.argv[1], sys.argv[2], sys.argv[3] == 'on', sys.argv[4]
os.environ['VTSFM_PRECISION'] = precision
os.environ['VTSFM_TOTO_REQUEST_SPLIT'] = '1' if split else '0'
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

from test_toto_runtime import plan, prepare  # noqa: E402
from vtsfm.adapters.toto2.runtime import TotoRuntime  # noqa: E402
from vtsfm.adapters.toto2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402

SHAPES = [(512, 96), (2048, 720), (4096, 720), (8192, 720)]
COUNTS = (4, 8, 16)
REPEATS = 5

directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = TotoRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
runtime.model.cuda().eval()
assert (runtime.request_split is not None) == split
print('precision', runtime.precision, 'split', split, 'tf32 matmul', torch.backends.cuda.matmul.allow_tf32,
      torch.cuda.get_device_name(0), flush=True)

histories = np.asarray(np.load(data_path)['series'], dtype=np.float64)
device = torch.device('cuda')


def requests(count, width, horizon):
    out = []
    for index in range(count):
        channel = index % histories.shape[0]
        start = (index * 389 + 97) % (histories.shape[1] - width)
        out.append(prepare(None, f'r{index}', [histories[channel, start:start + width].tolist()], horizon, device=device))
    return out


def run(batch):
    return runtime.execute(batch).values


def timed(batch):
    samples = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run(batch)
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples)), samples


results = {'precision': precision, 'split': split, 'gpu': torch.cuda.get_device_name(0), 'cases': []}
with torch.inference_mode():
    for width, horizon in SHAPES:
        for count in COUNTS:
            case = {'width': width, 'horizon': horizon, 'requests': count}
            try:
                parts = requests(count, width, horizon)
                batch = plan(*parts)
                run(batch)  # warmup
                case['median_ms'], samples = timed(batch)
                case['median_ms'] *= 1e3
                case['samples_ms'] = [s * 1e3 for s in samples]
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                values = run(batch)
                torch.cuda.synchronize()
                case['peak_above_resident_mib'] = (torch.cuda.max_memory_allocated() - base) / 2**20
                if split and count == 8:
                    alone = [run(plan(part)) for part in parts]
                    case['bit_identical_to_solo'] = all(torch.equal(values[i:i + 1], a) for i, a in enumerate(alone))
                    case['max_abs_vs_solo'] = max(float((values[i:i + 1].float() - a.float()).abs().max())
                                                  for i, a in enumerate(alone))
                del values, batch, parts
            except torch.OutOfMemoryError as error:
                case['error'] = f'OOM: {str(error)[:120]}'
            torch.cuda.empty_cache()
            results['cases'].append(case)
            print(json.dumps({k: v for k, v in case.items() if k != 'samples_ms'}), flush=True)
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
