"""Probe mixed-horizon Moirai fusion past step 192 with the experimental request split (#151).

Requests whose horizons end in the same 64-step block (193 and 256, 300 and 320, 900 and 960, 1000 and 1024)
go through execute_scheduled with horizon fusion, the serving scheduler, and each output is compared with the
same request scheduled alone at rtol = atol = 1e-4. The call trace confirms that the requests shared a call.
Run in .venv-moirai2, FP32, with VTSFM_MOIRAI_REQUEST_SPLIT=1 (and once without, as the control), and
PYTHONPATH=src:tests:.:

  python benchmarks/moirai_mixed_horizon_probe.py out.json ~/vtsfm/issue52/metropt/data.npz
"""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

out_path, data_path = sys.argv[1], sys.argv[2]
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ.setdefault('VTSFM_FORECAST_EXECUTION', 'eager')

from huggingface_hub import snapshot_download  # noqa: E402 (TF32 env must be set before Torch loads)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from uni2ts.model.moirai2 import Moirai2Module  # noqa: E402

from vtsfm.adapters import get_adapter  # noqa: E402
from vtsfm.adapters.execution_batch import execute_scheduled, horizon_fusion_limit  # noqa: E402
from vtsfm.adapters.moirai2.runtime import MoiraiRuntime  # noqa: E402
from vtsfm.adapters.moirai2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402
from vtsfm.admission import resolve_cost  # noqa: E402

PAIRS = ((193, 256), (300, 320), (900, 960), (1000, 1024))
HISTORIES = (128, 512)
COUNTS = (2, 8)

spec = get_adapter('moirai2')
directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = MoiraiRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(Moirai2Module.from_pretrained(directory).state_dict(), strict=True)
runtime.model.to(device='cuda', dtype=torch.float32).eval()
print('split', runtime.request_split is not None, 'fusion limit', horizon_fusion_limit(spec), 'precision', runtime.precision,
      'tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0), flush=True)

data = np.load(data_path)
columns = [np.asarray(data[name]) for name in data.files]
columns = [c for array in columns for c in ([array] if array.ndim == 1 else list(array.T if array.shape[0] > array.shape[1] else array))]
columns = [c[np.isfinite(c)] for c in columns if c.dtype.kind == 'f']
columns = [c for c in columns if len(c) > 600 and np.std(c) > 0]


def request(index, width, horizon):
    series = columns[index % len(columns)]
    start = (index * 7919 + 131) % (len(series) - width)
    context = torch.as_tensor(series[start:start + width], dtype=torch.float32, device='cuda')[None]
    return SimpleNamespace(request_id=f'r{index}', item_ids=(f'r{index}-0',), context=context,
                           context_lengths=(width,), horizon=horizon)


def schedule(requests, trace):
    trace.unlink(missing_ok=True)
    outputs = list(execute_scheduled(runtime, spec, requests, 8, str(trace), limits=spec.admission_limits,
                                     cost_for_shape=resolve_cost(spec), fuse_horizons=True))
    events = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
    return outputs, events


trace = Path(out_path).with_suffix('.calls.jsonl')
results = {'split': runtime.request_split is not None, 'gpu': torch.cuda.get_device_name(0), 'cases': []}
with torch.inference_mode():
    for width in HISTORIES:
        for short, long in PAIRS:
            for count in COUNTS:
                requests = [request(i, width, short if i % 2 == 0 else long) for i in range(count)]
                alone = [schedule([r], trace)[0][0] for r in requests]
                # The same request alone at the call's padded horizon, cut back to its own: separates drift from
                # the shared call itself from drift caused by forecasting further than the request asked for.
                padded = [schedule([SimpleNamespace(**{**vars(r), 'horizon': long})], trace)[0][0][..., :r.horizon]
                          for r in requests]
                fused, events = schedule(requests, trace)
                diffs = []
                first = None
                failing = 0
                failing_horizons = []
                padded_diffs = []
                padded_vs_fused = []
                for r, result, reference, pad in zip(requests, fused, alone, padded, strict=True):
                    assert result.shape == reference.shape, (result.shape, reference.shape)
                    ratio = ((result - reference).abs() / (1e-4 + 1e-4 * reference.abs())).reshape(-1, result.shape[-1]).amax(0)
                    bad = torch.nonzero(ratio > 1).flatten()
                    failing += bool(len(bad))
                    if len(bad):
                        failing_horizons.append(r.horizon)
                        first = int(bad[0]) + 1 if first is None else min(first, int(bad[0]) + 1)
                    diffs.append(float((result - reference).abs().max()))
                    padded_diffs.append(float((pad - reference).abs().max()))
                    padded_vs_fused.append(float((result - pad).abs().max()))
                case = {'width': width, 'horizons': [short, long], 'requests': count, 'max_abs': max(diffs),
                        'exact': all(torch.equal(a, b) for a, b in zip(fused, alone)), 'first_failing_step': first,
                        'requests_failing': failing, 'failing_horizons': failing_horizons,
                        'padded_alone_vs_alone_max_abs': max(padded_diffs), 'fused_vs_padded_alone_max_abs': max(padded_vs_fused),
                        'calls': [(e['kind'], len(e['request_ids']), e['horizon']) for e in events]}
                results['cases'].append(case)
                print(json.dumps(case), flush=True)
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
