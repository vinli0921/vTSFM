"""Check Toto dynamic CUDA graphs (VTSFM_TOTO_FORECAST_GRAPH_SHAPE=dynamic) against eager execution.

Requests go through TotoRuntime.execute on MetroPT windows, one row each, with
runtime.fixed_forecast = TotoForecastGraph('dynamic'). Each call shape is called five times with different
windows: two eager calls, the capture call, then two replays. Every output is compared with the same call run
eagerly (fixed_forecast detached). Then eager and replay time per call (median of 5, CUDA-synced), allocator
growth per resident graph, an eviction pass with more than DYNAMIC_GRAPH_LIMIT shapes, and memory after close.

Run on an idle GPU in .venv-toto2 with PYTHONPATH=src:tests:.:
  python benchmarks/toto_dynamic_graph_probe.py out.json data.npz
"""
from dataclasses import replace
import json
import os
import sys
import time

os.environ.update(VTSFM_PRECISION='fp32', NVIDIA_TF32_OVERRIDE='0', VTSFM_FORECAST_EXECUTION='eager',
                  VTSFM_TOTO_FAST_UNIT_SCALING='stride-aware', VTSFM_TOTO_FORECAST_GRAPH_SHAPE='dynamic')

from pathlib import Path  # noqa: E402 (settings must be in the environment before the runtime loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
import torch  # noqa: E402

from test_toto_runtime import plan, prepare  # noqa: E402
from vtsfm.adapters.toto2.graph_config import DYNAMIC_GRAPH_LIMIT  # noqa: E402
from vtsfm.adapters.toto2.graph_serving import TotoForecastGraph  # noqa: E402
from vtsfm.adapters.toto2.runtime import TotoRuntime  # noqa: E402
from vtsfm.adapters.toto2.spec import MODEL_ID, MODEL_REVISION, TOTO2  # noqa: E402

# (history length per single-row request, horizon). Ragged calls and widths that are not whole patches
# exercise the left padding in try_forecast; the last two run more than one 768-step decode block.
SHAPES = [
    ([512], 96), ([512] * 4, 96), ([500, 512, 300], 96), ([1000, 700], 64),
    ([2048] * 8, 720), ([1500, 2048, 1999, 100], 336), ([4096] * 2, 720), ([3000] * 16, 96),
    ([777] * 5, 64), ([512] * 16, 336), ([2048, 1024], 1000), ([256], 900),
]
CALLS = 5
TIMING = 5

out_path, data_path = sys.argv[1], sys.argv[2]
directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = TotoRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
runtime.model.cuda().eval()
histories = np.asarray(np.load(data_path)['series'], dtype=np.float64)
device = torch.device('cuda')
# Context fusion marks prepared requests ragged; execute() accepts that flag.
RAGGED = replace(TOTO2.execution_capabilities, supports_ragged_batching=True)
print('tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0), flush=True)


def batch(lengths, horizon, call):
    parts = []
    for index, length in enumerate(lengths):
        channel = (index + call) % histories.shape[0]
        start = (index * 389 + call * 613 + 97) % (histories.shape[1] - length)
        # One key width per call, as context fusion gives; execute() trims to the longest history.
        parts.append(prepare(None, f'r{index}', [histories[channel, start:start + length].tolist()], horizon,
                             width=max(lengths), device=device, capabilities=RAGGED))
    return plan(*parts)


def run(prepared, graph):
    runtime.fixed_forecast = graph
    try:
        return runtime.execute(prepared).values
    finally:
        runtime.fixed_forecast = None


def timed(prepared, graph):
    samples = []
    for _ in range(TIMING):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run(prepared, graph)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return float(np.median(samples))


def mib(value):
    return value / 2**20


def memory():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated(), torch.cuda.memory_reserved()


graph = TotoForecastGraph('dynamic')
graph.warm(runtime)
results = {'gpu': torch.cuda.get_device_name(0), 'graph_limit': DYNAMIC_GRAPH_LIMIT, 'shapes': []}
with torch.inference_mode():
    run(batch([512], 96, 0), None)  # load kernels before the memory baseline
    torch.cuda.empty_cache()
    base_allocated, base_reserved = memory()
    results['baseline_mib'] = {'allocated': mib(base_allocated), 'reserved': mib(base_reserved)}
    for lengths, horizon in SHAPES:
        record = {'lengths': lengths, 'horizon': horizon, 'calls': []}
        try:
            for call in range(CALLS):
                prepared = batch(lengths, horizon, call)
                expected = run(prepared, None)
                before_seconds, before_memory = graph.setup['capture_seconds'], memory()
                replays_before = graph.snapshot()['graph_replays']
                values = run(prepared, graph)
                after_memory = memory()
                record['calls'].append({
                    'route': 'replay' if graph.snapshot()['graph_replays'] > replays_before else 'eager',
                    'bit_identical': torch.equal(values, expected),
                    'max_abs': float((values - expected).abs().max()),
                    'capture_s': graph.setup['capture_seconds'] - before_seconds,
                    'allocated_delta_mib': mib(after_memory[0] - before_memory[0]),
                    'reserved_delta_mib': mib(after_memory[1] - before_memory[1]),
                })
            record['eager_ms'] = timed(prepared, None)
            record['replay_ms'] = timed(prepared, graph)
        except Exception as error:  # keep the other shapes
            record['error'] = f'{type(error).__name__}: {str(error)[:300]}'
        record['resident_graphs'] = graph.snapshot()['resident_graphs']
        allocated, reserved = memory()
        record['resident_mib'] = {'allocated': mib(allocated - base_allocated), 'reserved': mib(reserved - base_reserved)}
        results['shapes'].append(record)
        brief = {k: v for k, v in record.items() if k != 'calls'}
        brief['routes'] = ''.join(c['route'][0] for c in record['calls'])
        brief['all_identical'] = all(c['bit_identical'] for c in record['calls'])
        brief['max_abs'] = max((c['max_abs'] for c in record['calls']), default=None)
        brief['capture_s'] = sum(c['capture_s'] for c in record['calls'])
        print(json.dumps(brief), flush=True)

    # Eviction: add single-row C512 shapes with new horizons until more than the limit have been captured.
    eviction = {'calls': 0, 'mismatches': 0}
    extra = DYNAMIC_GRAPH_LIMIT - graph.snapshot()['resident_graphs'] + 4
    for offset in range(extra):
        for call in range(3):
            prepared = batch([512], 128 + offset, call)
            eviction['calls'] += 1
            eviction['mismatches'] += not torch.equal(run(prepared, graph), run(prepared, None))
    # The first shape was evicted; record how it routes when it returns.
    lengths, horizon = SHAPES[0]
    routes = []
    for call in range(3):
        replays_before = graph.snapshot()['graph_replays']
        prepared = batch(lengths, horizon, call)
        eviction['mismatches'] += not torch.equal(run(prepared, graph), run(prepared, None))
        routes.append('r' if graph.snapshot()['graph_replays'] > replays_before else 'e')
    eviction['first_shape_routes_after_eviction'] = ''.join(routes)
    allocated, reserved = memory()
    eviction['resident_mib'] = {'allocated': mib(allocated - base_allocated), 'reserved': mib(reserved - base_reserved)}
    eviction['snapshot'] = graph.snapshot()
    results['eviction'] = eviction
    print(json.dumps({k: v for k, v in eviction.items() if k != 'snapshot'}), flush=True)
    print(json.dumps({k: v for k, v in eviction['snapshot'].items() if k != 'replays_by_shape'}), flush=True)

    graph.close()
    torch.cuda.empty_cache()
    allocated, reserved = memory()
    results['after_close_mib'] = {'allocated': mib(allocated - base_allocated), 'reserved': mib(reserved - base_reserved)}
    print('after close', json.dumps(results['after_close_mib']), flush=True)
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
