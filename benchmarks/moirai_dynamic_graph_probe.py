"""Native check of Moirai dynamic CUDA graphs (MoiraiForecastGraph(mode='dynamic')), without HTTP.

The runtime gets the dynamic owner as the worker builds it (owner.warm(runtime)). Each call shape (rows, context,
horizon) is called CALLS times with different MetroPT windows (every third one mean-centred) through
runtime._forecast_by_length, as execute() calls it for equal-length rows. Each output is compared with the same
call run eagerly with the owner detached. A 30 ms pause before each served call marks the worker idle, so the
third call captures (the owner defers captures while calls arrive less than 20 ms apart).

Reports per shape: routes (e = eager fallback, r = replay), max abs difference, bit identity and the
rtol = atol = 1e-4 check, eager and replay ms (median of 5, CUDA-synced), capture seconds and allocator growth
per graph. Then the snapshot, allocator memory with all graphs resident and after close, and the NVML peak
sampled every 10 ms over the whole run.

Run on an idle GPU in .venv-moirai2 with PYTHONPATH=src:tests:.:
  python benchmarks/moirai_dynamic_graph_probe.py OUT.json data.npz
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
import torch  # noqa: E402
from uni2ts.model.moirai2 import Moirai2Module  # noqa: E402

from vtsfm.adapters.moirai2.forecast_graph import MoiraiForecastGraph  # noqa: E402
from vtsfm.adapters.moirai2.runtime import MoiraiRuntime  # noqa: E402
from vtsfm.adapters.moirai2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402

# (rows, context, horizon); Moirai keeps its eight-row cap, so 8x1024 H192 replaces 16x512 H96.
SHAPES = [(1, 512, 96), (8, 512, 96), (1, 2048, 720), (8, 2048, 720), (4, 2048, 96), (2, 512, 1024),
          (3, 1024, 336), (8, 1024, 192)]
CALLS = 6
TIMING = 5
IDLE_S = 0.03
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
runtime = MoiraiRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(Moirai2Module.from_pretrained(directory).state_dict(), strict=True)
runtime.model.to(device='cuda', dtype=torch.float32).eval()
histories = np.asarray(np.load(data_path)['series'], dtype=np.float64)
try:
    peak = NvmlPeak()
except Exception as error:  # keep the probe running without NVML
    print('nvml unavailable', error, flush=True)
    peak = None
owner = MoiraiForecastGraph(mode='dynamic')
owner.warm(runtime)
print('tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0), 'attention', runtime.attention_mode,
      'limit', owner.limit, flush=True)


def inputs(rows, width, call):
    values = np.zeros((rows, width))
    for row in range(rows):
        channel = (row + call) % histories.shape[0]
        start = (row * 389 + call * 613 + 97) % (histories.shape[1] - width)
        series = histories[channel, start:start + width]
        values[row] = series - series.mean() if call % 3 == 2 else series
    return torch.tensor(values, dtype=torch.float32, device=device)


def forecast(context, horizon, graph):
    observed = torch.ones_like(context, dtype=torch.bool)
    padding = torch.zeros_like(observed)
    runtime.fixed_forecast = graph
    try:
        return runtime._forecast_by_length(context, observed, padding, horizon, [context.shape[1]] * context.shape[0])
    finally:
        runtime.fixed_forecast = None


def median_ms(function):
    samples = []
    for _ in range(TIMING):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return float(np.median(samples))


torch.cuda.synchronize()
start = {'allocated_mib': torch.cuda.memory_allocated() / 2**20, 'reserved_mib': torch.cuda.memory_reserved() / 2**20}
results = {'gpu': torch.cuda.get_device_name(0), 'attention': runtime.attention_mode, 'start_memory': start, 'shapes': []}
with torch.inference_mode():
    for rows, width, horizon in SHAPES:
        record = {'shape': [rows, width, horizon], 'calls': []}
        try:
            for call in range(CALLS):
                context = inputs(rows, width, call)
                time.sleep(IDLE_S)
                before = owner.snapshot()
                torch.cuda.synchronize()
                allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
                values = forecast(context, horizon, owner)
                torch.cuda.synchronize()
                after = owner.snapshot()
                if after['capture_attempts'] > before['capture_attempts']:
                    record['capture_s'] = after['setup']['capture_seconds'] - before['setup']['capture_seconds']
                    record['graph_allocated_mib'] = (torch.cuda.memory_allocated() - allocated) / 2**20
                    record['graph_reserved_mib'] = (torch.cuda.memory_reserved() - reserved) / 2**20
                reference = forecast(context, horizon, None)
                difference = (values - reference).abs()
                record['calls'].append({'route': 'replay' if after['graph_replays'] > before['graph_replays'] else 'eager',
                                        'max_abs': float(difference.max()),
                                        'bit_identical': bool(torch.equal(values, reference)),
                                        'pass_1e-4': bool((difference <= 1e-4 + 1e-4 * reference.abs()).all())})
            context = inputs(rows, width, 0)
            record['eager_ms'] = median_ms(lambda: forecast(context, horizon, None))
            record['replay_ms'] = median_ms(lambda: forecast(context, horizon, owner))
        except Exception as failure:  # keep the other shapes
            record['error'] = f'{type(failure).__name__}: {str(failure)[:400]}'
        replays = [c for c in record['calls'] if c['route'] == 'replay']
        record['routes'] = ''.join(c['route'][0] for c in record['calls'])
        record['max_abs'] = max((c['max_abs'] for c in replays), default=None)
        record['bit_identical'] = all(c['bit_identical'] for c in replays) if replays else None
        record['fail_1e-4'] = sum(not c['pass_1e-4'] for c in record['calls'])
        results['shapes'].append(record)
        print(json.dumps({k: v for k, v in record.items() if k != 'calls'}), flush=True)
    torch.cuda.synchronize()
    snapshot = owner.snapshot()
    results['snapshot'] = snapshot
    results['resident_memory'] = {
        'allocated_mib': torch.cuda.memory_allocated() / 2**20, 'reserved_mib': torch.cuda.memory_reserved() / 2**20,
        'allocated_vs_start_mib': torch.cuda.memory_allocated() / 2**20 - start['allocated_mib'],
        'reserved_vs_start_mib': torch.cuda.memory_reserved() / 2**20 - start['reserved_mib'],
        'max_allocated_mib': torch.cuda.max_memory_allocated() / 2**20}
    owner.close()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    results['after_close'] = {'allocated_mib': torch.cuda.memory_allocated() / 2**20,
                              'reserved_mib': torch.cuda.memory_reserved() / 2**20}
    if peak is not None:
        results['nvml_peak_gib'] = peak.close() / 2**30
print('snapshot', json.dumps({k: v for k, v in snapshot.items() if k != 'replays_by_shape'}), flush=True)
print('resident', json.dumps(results['resident_memory']), 'after_close', json.dumps(results['after_close']),
      'nvml_peak_gib', results.get('nvml_peak_gib'), flush=True)
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
