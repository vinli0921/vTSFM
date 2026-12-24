"""Native check of TimesFM dense-dynamic CUDA graphs (DynamicFixedForecast), without HTTP.

The runtime gets the dynamic policy as serving builds it (policy.warm(runtime), split_linear_any_shape on as the
worker sets for VTSFM_FUSE_CONTEXTS=1). Each layout (rows per request, context, horizon) is called CALLS times
with different MetroPT windows (two of them mean-centred so they hold negative values): policy.try_forecast with
request_rows, falling back to runtime._forecast and policy.finished() as TimesFMRuntime.execute does. Every
output is compared with eager runtime._forecast on the same input, with split_linear_any_shape False and True.

Reports per layout: routes (e = eager fallback, r = replay), max abs difference and the rtol = atol = 1e-4 check
against both eager references, eager and replay ms (median of 5, CUDA-synced), capture seconds, and allocator
growth per owner. Then the snapshot, allocator memory with all owners resident and after close, and the NVML
peak sampled every 10 ms over the whole run.

Run on an idle GPU in .venv-timesfm25 with PYTHONPATH=src:tests:.:
  python benchmarks/timesfm_dynamic_graph_probe.py OUT.json data.npz
"""
import json
import os
import sys
import threading
import time

out_path, data_path = sys.argv[1], sys.argv[2]
os.environ.update(VTSFM_PRECISION='fp32', NVIDIA_TF32_OVERRIDE='0', VTSFM_FORECAST_EXECUTION='eager')

from pathlib import Path  # noqa: E402 (settings must be in the environment before the runtime loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
import torch  # noqa: E402

from vtsfm.adapters.timesfm25.graph_serving import DynamicFixedForecast  # noqa: E402
from vtsfm.adapters.timesfm25.runtime import TimesFMRuntime  # noqa: E402
from vtsfm.adapters.timesfm25.spec import MODEL_ID, MODEL_REVISION  # noqa: E402

# (rows per request, context, horizon)
LAYOUTS = [((1,), 512, 96), ((1,) * 8, 512, 96), ((1,), 2048, 720), ((1,) * 4, 2048, 96), ((2,), 512, 1024),
           ((1, 2, 1), 1024, 336), ((1,) * 8, 2048, 720), ((1,) * 16, 512, 96)]
CALLS = 6
TIMING = 5
device = torch.device('cuda')


class NvmlPeak:
    """Sample this GPU's used memory every 10 ms (NVML residency, not allocator memory)."""

    def __init__(self):
        import pynvml

        pynvml.nvmlInit()
        index = int(os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0])
        self.handle, self.nvml, self.peak, self.stop = pynvml.nvmlDeviceGetHandleByIndex(index), pynvml, 0, False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)
            time.sleep(0.01)

    def close(self):
        self.stop = True
        self.thread.join()
        return self.peak


directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = TimesFMRuntime({})
runtime.model.load_state_dict(load_file(str(directory / 'model.safetensors')))
runtime.model.cuda().float().eval()
histories = np.asarray(np.load(data_path)['series'], dtype=np.float64)
try:
    peak = NvmlPeak()
except Exception as error:  # keep the probe running without NVML
    print('nvml unavailable', error, flush=True)
    peak = None
policy = DynamicFixedForecast()
policy.warm(runtime)
runtime.fixed_forecast = policy
runtime.split_linear_any_shape = True
print('tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0),
      'capability', torch.cuda.get_device_capability(0), 'flip_layout', runtime.flip_layout, flush=True)


def inputs(rows, width, call):
    values = np.zeros((rows, width))
    for row in range(rows):
        channel = (row + call) % histories.shape[0]
        start = (row * 389 + call * 613 + 97) % (histories.shape[1] - width)
        series = histories[channel, start:start + width]
        values[row] = series - series.mean() if call % 3 == 2 else series
    return torch.tensor(values, dtype=torch.float32, device=device)


def eager(context, horizon, request_rows, fused):
    runtime.split_linear_any_shape = fused
    try:
        return runtime._forecast(context, torch.ones_like(context, dtype=torch.bool), horizon, request_rows=request_rows)
    finally:
        runtime.split_linear_any_shape = True


def served(context, horizon, request_rows):
    """Follow TimesFMRuntime.execute for an equal-length call."""
    output = policy.try_forecast(context, horizon, prevalidated=True, request_rows=request_rows)
    if output is not None:
        return output, True
    output = runtime._forecast(context, torch.ones_like(context, dtype=torch.bool), horizon, request_rows=request_rows)
    policy.finished()
    return output, False


def median_ms(function):
    samples = []
    for _ in range(TIMING):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return float(np.median(samples))


def check(values, reference):
    difference = (values - reference).abs()
    return {'max_abs': float(difference.max()), 'bit_identical': bool(torch.equal(values, reference)),
            'pass_1e-4': bool((difference <= 1e-4 + 1e-4 * reference.abs()).all())}


torch.cuda.synchronize()
start = {'allocated_mib': torch.cuda.memory_allocated() / 2**20, 'reserved_mib': torch.cuda.memory_reserved() / 2**20}
results = {'gpu': torch.cuda.get_device_name(0), 'start_memory': start, 'layouts': []}
with torch.inference_mode():
    for request_rows, width, horizon in LAYOUTS:
        rows = sum(request_rows)
        record = {'request_rows': list(request_rows), 'width': width, 'horizon': horizon, 'calls': []}
        try:
            for call in range(CALLS):
                context = inputs(rows, width, call)
                attempts, seconds = policy.capture_attempts, policy.capture_seconds
                torch.cuda.synchronize()
                allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
                values, replayed = served(context, horizon, request_rows)
                torch.cuda.synchronize()
                if policy.capture_attempts > attempts:
                    record['capture_s'] = policy.capture_seconds - seconds
                    record['owner_allocated_mib'] = (torch.cuda.memory_allocated() - allocated) / 2**20
                    record['owner_reserved_mib'] = (torch.cuda.memory_reserved() - reserved) / 2**20
                entry = {'route': 'replay' if replayed else 'eager',
                         'all_positive': bool((context >= 0).all())}
                for fused in (False, True):
                    entry['fused' if fused else 'unfused'] = check(values, eager(context, horizon, request_rows, fused))
                record['calls'].append(entry)
            context = inputs(rows, width, 0)
            record['eager_ms'] = median_ms(lambda: eager(context, horizon, request_rows, True))
            record['replay_ms'] = median_ms(lambda: served(context, horizon, request_rows))
        except Exception as failure:  # keep the other layouts
            record['error'] = f'{type(failure).__name__}: {str(failure)[:400]}'
        replays = [c for c in record['calls'] if c['route'] == 'replay']
        record['routes'] = ''.join(c['route'][0] for c in record['calls'])
        for variant in ('unfused', 'fused'):
            record[f'{variant}_max_abs'] = max((c[variant]['max_abs'] for c in replays), default=None)
            record[f'{variant}_bit_identical'] = all(c[variant]['bit_identical'] for c in replays) if replays else None
            record[f'{variant}_fail_1e-4'] = sum(not c[variant]['pass_1e-4'] for c in record['calls'])
        results['layouts'].append(record)
        print(json.dumps({k: v for k, v in record.items() if k != 'calls'}), flush=True)
    torch.cuda.synchronize()
    snapshot = policy.snapshot()
    results['snapshot'] = snapshot
    results['resident_memory'] = {
        'allocated_mib': torch.cuda.memory_allocated() / 2**20, 'reserved_mib': torch.cuda.memory_reserved() / 2**20,
        'allocated_vs_start_mib': torch.cuda.memory_allocated() / 2**20 - start['allocated_mib'],
        'reserved_vs_start_mib': torch.cuda.memory_reserved() / 2**20 - start['reserved_mib'],
        'max_allocated_mib': torch.cuda.max_memory_allocated() / 2**20}
    policy.close()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    results['after_close'] = {'allocated_mib': torch.cuda.memory_allocated() / 2**20,
                              'reserved_mib': torch.cuda.memory_reserved() / 2**20}
    if peak is not None:
        results['nvml_peak_gib'] = peak.close() / 2**30
print('snapshot', json.dumps(snapshot), flush=True)
print('resident', json.dumps(results['resident_memory']), 'after_close', json.dumps(results['after_close']),
      'nvml_peak_gib', results.get('nvml_peak_gib'), flush=True)
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
