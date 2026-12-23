"""Probe the experimental Moirai request split (#151) through MoiraiRuntime.execute, the serving path.

Each case forecasts every request alone, then all of them in one shared call, and compares each request's
rows with its solo forecast at rtol = atol = 1e-4. Histories are MetroPT windows from the prepared fixture.
Run once with VTSFM_MOIRAI_REQUEST_SPLIT=1 and once without (the control), in .venv-moirai2, FP32, on an
idle GPU, with PYTHONPATH=src:tests:.:

  python benchmarks/moirai_request_split_probe.py out.json ~/vtsfm/issue52/metropt/data.npz
"""
import json
import os
import sys
import time

out_path, data_path = sys.argv[1], sys.argv[2]
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ.setdefault('VTSFM_FORECAST_EXECUTION', 'eager')

from pathlib import Path  # noqa: E402 (TF32 env must be set before Torch loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from uni2ts.model.moirai2 import Moirai2Module  # noqa: E402

from test_moirai_runtime import QUANTILES, plan, prepare  # noqa: E402
from vtsfm.adapters.moirai2.runtime import REQUEST_SPLIT_ENV, MoiraiRuntime  # noqa: E402
from vtsfm.adapters.moirai2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402

HISTORIES = (128, 512, 2048)
HORIZON = 1024
# (requests, rows per request)
LAYOUTS = ((2, 1), (8, 1), (4, 2))
BLOCK = 64

directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = MoiraiRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(Moirai2Module.from_pretrained(directory).state_dict(), strict=True)
runtime.model.to(device='cuda', dtype=torch.float32).eval()
split = os.environ.get(REQUEST_SPLIT_ENV) == '1'
print('split', split, 'wrapped linears', getattr(runtime.request_split, 'wrapped', 0), 'precision', runtime.precision,
      'tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0), flush=True)

# Every float column of the fixture is a series; windows start at spread-out offsets.
data = np.load(data_path)
columns = []
for name in data.files:
    array = np.asarray(data[name])
    if array.dtype.kind == 'f' and array.ndim in (1, 2):
        columns += [array] if array.ndim == 1 else list(array.T if array.shape[0] > array.shape[1] else array)
columns = [c[np.isfinite(c)] for c in columns]
columns = [c for c in columns if len(c) >= max(HISTORIES) + 16 and np.std(c) > 0]
print('fixture arrays', data.files, 'usable series', len(columns), 'length', len(columns[0]), flush=True)


def windows(count, width):
    picked = []
    for index in range(count):
        series = columns[index % len(columns)]
        start = (index * 7919 + 131) % (len(series) - width)
        picked.append(series[start:start + width].astype(np.float64).tolist())
    return picked


class Moirai:  # what tests/test_moirai_runtime.prepare expects
    device = torch.device('cuda:0')
    runtime = runtime


def compare(candidate, reference):
    ratio = (candidate - reference).abs() / (1e-4 + 1e-4 * reference.abs())
    worst = ratio.reshape(-1, ratio.shape[-1]).amax(dim=0)
    failing = torch.nonzero(worst > 1).flatten()
    return {'max_abs': float((candidate - reference).abs().max()), 'bit_identical': bool(torch.equal(candidate, reference)),
            'first_failing_step': int(failing[0]) + 1 if len(failing) else None,
            'worst_ratio_per_block': [round(float(worst[i:i + BLOCK].max()), 4) for i in range(0, worst.shape[0], BLOCK)]}


def timed(fn, repeat=3):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeat


results = {'split': split, 'gpu': torch.cuda.get_device_name(0), 'cases': []}
with torch.inference_mode():
    for width in HISTORIES:
        for count, rows in LAYOUTS:
            histories = windows(count * rows, width)
            requests = [prepare(Moirai, f'r{i}', histories[i * rows:(i + 1) * rows], HORIZON, QUANTILES)
                        for i in range(count)]
            alone = [runtime.execute(plan(request)).values for request in requests]
            shared = runtime.execute(plan(*requests)).values
            per_request = [compare(shared[i * rows:(i + 1) * rows], alone[i]) for i in range(count)]
            case = {'width': width, 'requests': count, 'rows_per_request': rows,
                    'max_abs': max(r['max_abs'] for r in per_request),
                    'bit_identical': all(r['bit_identical'] for r in per_request),
                    'requests_failing': sum(r['first_failing_step'] is not None for r in per_request),
                    'first_failing_step': min((r['first_failing_step'] for r in per_request
                                               if r['first_failing_step'] is not None), default=None),
                    'worst_ratio_per_block': [max(r['worst_ratio_per_block'][b] for r in per_request)
                                              for b in range(len(per_request[0]['worst_ratio_per_block']))],
                    'shared_call_s': timed(lambda: runtime.execute(plan(*requests))),
                    'solo_calls_s': timed(lambda: [runtime.execute(plan(r)) for r in requests])}
            results['cases'].append(case)
            print(json.dumps({k: v for k, v in case.items() if k != 'worst_ratio_per_block'}), flush=True)
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
