"""Check shared dynamic Toto graphs (rounded call shapes, both fusion options) against eager calls.

TotoForecastGraph('dynamic') maps each call to dynamic_graph_shape(..., fuse_contexts=True, fuse_horizons=True)
with the default admission limits, as the served model does with both fusion options on. Twelve call shapes with
row counts that are not powers of two, widths 300-3000 (ragged members included) and horizons 24-720 are each
called five times with different MetroPT windows. Every graph output is compared with (i) the same unrounded
batch run eagerly and (ii) each request run alone eagerly. Also eager vs replay time and the graphs used.

Run on an idle GPU in .venv-toto2 with PYTHONPATH=src:tests:.:
  python benchmarks/toto_dynamic_share_probe.py out.json data.npz
"""
from functools import partial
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
from vtsfm.adapters.toto2.admission import DEFAULT_LIMITS  # noqa: E402
from vtsfm.adapters.toto2.graph_config import dynamic_graph_shape  # noqa: E402
from vtsfm.adapters.toto2.graph_serving import TotoForecastGraph  # noqa: E402
from vtsfm.adapters.toto2.runtime import TotoRuntime  # noqa: E402
from vtsfm.adapters.toto2.spec import MODEL_ID, MODEL_REVISION, TOTO2  # noqa: E402

SHAPES = [
    ([300] * 3, 24), ([700] * 5, 96), ([1000, 640, 900], 64), ([2048] * 3, 720),
    ([3000] * 6, 336), ([450, 300], 48), ([1500] * 7, 200), ([2500, 1200, 3000], 96),
    ([600] * 9, 24), ([350, 512, 480, 333, 400], 90), ([1800] * 11, 500), ([3000, 2900], 720),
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
mapping = partial(dynamic_graph_shape, limits=DEFAULT_LIMITS, fuse_contexts=True, fuse_horizons=True)
print('tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0), flush=True)


def requests(lengths, horizon, call):
    parts = []
    for index, length in enumerate(lengths):
        channel = (index + call) % histories.shape[0]
        start = (index * 389 + call * 613 + 97) % (histories.shape[1] - length)
        # One key width per call, as context fusion gives; execute() trims to the longest history.
        parts.append(prepare(None, f'r{index}', [histories[channel, start:start + length].tolist()], horizon,
                             width=max(lengths), device=device, capabilities=RAGGED))
    return parts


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


def error(values, reference):
    difference = (values - reference).abs()
    return float(difference.max()), float(difference.max() / reference.abs().max().clamp_min(1e-12))


def rounded_eager_identical(prepared, horizon):
    """Replay the call's graph and run its rounded batch eagerly; True if they match bit for bit."""
    length = max(n for request in prepared.requests for n in request.context_lengths)
    context = torch.cat([request.context[:, -length:] for request in prepared.requests])
    observed = torch.cat([request.observed_mask[:, -length:] for request in prepared.requests])
    rows = len(context)
    shape = mapping(rows, -(-length // 32) * 32, horizon)
    replay = graph.try_forecast(context, observed, horizon)
    padded = torch.nn.functional.pad(context, (shape[1] - length, 0))
    mask = torch.nn.functional.pad(observed, (shape[1] - length, 0), value=False)
    padded = torch.cat([padded, padded[-1:].expand(shape[0] - rows, -1)])
    mask = torch.cat([mask, mask[-1:].expand(shape[0] - rows, -1)])
    eager = runtime._forecast(padded, mask, shape[2])[:rows, :, :horizon]
    return replay is not None and torch.equal(replay, eager)


graph = TotoForecastGraph('dynamic', mapping)
graph.warm(runtime)
torch.cuda.synchronize()
start_memory = {'allocated_mib': torch.cuda.memory_allocated() / 2**20, 'reserved_mib': torch.cuda.memory_reserved() / 2**20}
results = {'start_memory': start_memory, 'gpu': torch.cuda.get_device_name(0), 'shapes': []}
with torch.inference_mode():
    for lengths, horizon in SHAPES:
        if os.environ.get('SHARE_PROBE_SHAPES') and str(SHAPES.index((lengths, horizon))) not in os.environ['SHARE_PROBE_SHAPES'].split(','):
            continue
        width = -(-max(lengths) // 32) * 32
        record = {'lengths': lengths, 'horizon': horizon, 'graph_shape': list(mapping(len(lengths), width, horizon)),
                  'calls': []}
        try:
            for call in range(CALLS):
                parts = requests(lengths, horizon, call)
                prepared = plan(*parts)
                same_batch = run(prepared, None)
                replays_before = graph.snapshot()['graph_replays']
                values = run(prepared, graph)
                replayed = graph.snapshot()['graph_replays'] > replays_before
                alone = torch.cat([run(plan(part), None) for part in parts])
                if replayed:
                    record.setdefault('rounded_eager_identical', []).append(rounded_eager_identical(prepared, horizon))
                (batch_abs, batch_rel), (alone_abs, alone_rel) = error(values, same_batch), error(values, alone)
                record['calls'].append({'route': 'replay' if replayed else 'eager',
                                        'vs_batch_abs': batch_abs, 'vs_batch_rel': batch_rel,
                                        'vs_alone_abs': alone_abs, 'vs_alone_rel': alone_rel,
                                        'batch_identical': torch.equal(values, same_batch)})
            record['eager_ms'] = timed(prepared, None)
            record['replay_ms'] = timed(prepared, graph)
        except Exception as failure:  # keep the other shapes
            record['error'] = f'{type(failure).__name__}: {str(failure)[:300]}'
        results['shapes'].append(record)
        calls = [c for c in record['calls'] if c['route'] == 'replay']
        brief = {k: v for k, v in record.items() if k != 'calls'}
        brief['routes'] = ''.join(c['route'][0] for c in record['calls'])
        for key in ('vs_batch_abs', 'vs_batch_rel', 'vs_alone_abs', 'vs_alone_rel'):
            brief[key] = max((c[key] for c in calls), default=None)
        brief['rounded_eager_identical'] = all(record.get('rounded_eager_identical', [False]))
        brief['fail_1e-4'] = sum(c['vs_batch_abs'] > 1e-4 or c['vs_alone_abs'] > 1e-4 for c in calls)
        print(json.dumps(brief), flush=True)
    snapshot = graph.snapshot()
    results['snapshot'] = snapshot
    print(json.dumps({k: v for k, v in snapshot.items() if k != 'replays_by_shape'}), flush=True)
    print('graphs', len(snapshot['replays_by_shape']), json.dumps(snapshot['replays_by_shape']), flush=True)
    # Fill the resident limit with more single-row shapes and record allocator memory.
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    fill = []
    for width in (512, 1024, 2048, 4096):
        for horizon in (32, 64, 128, 256, 512, 768):
            if graph.snapshot()['resident_graphs'] >= graph.limit:
                break
            for call in range(3):
                # Leave an idle gap so a capture that waits for an idle worker still happens.
                time.sleep(0.03)
                run(plan(*requests([width], horizon, call)), graph)
            fill.append([width, horizon])
    torch.cuda.synchronize()
    snapshot = graph.snapshot()
    results['full'] = {'resident_graphs': snapshot['resident_graphs'], 'limit': graph.limit, 'evictions': snapshot['evictions'],
                       'allocated_mib': torch.cuda.memory_allocated() / 2**20, 'reserved_mib': torch.cuda.memory_reserved() / 2**20,
                       'allocated_vs_12_mib': (torch.cuda.memory_allocated() - base[0]) / 2**20,
                       'reserved_vs_12_mib': (torch.cuda.memory_reserved() - base[1]) / 2**20, 'fill_shapes': len(fill)}
    graph.close()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    results['full']['after_close_allocated_mib'] = torch.cuda.memory_allocated() / 2**20
    results['full']['after_close_reserved_mib'] = torch.cuda.memory_reserved() / 2**20
    print('full', json.dumps(results['full']), flush=True)
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
