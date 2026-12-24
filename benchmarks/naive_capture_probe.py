"""Feasibility probe: capture a whole TimesFM or Moirai forecast call as one CUDA graph, without the fixed-shape owners.

The capture mirrors Toto's _Capture (src/vtsfm/adapters/toto2/graph_serving.py): static input buffers, warmup calls
on a private stream, torch.cuda.graph around the runtime's own eager forecast function, replay after copying the
inputs in, and a cloned output. Per case it reports whether capture succeeds (with the error text if not), capture
seconds, eager and replay ms (median of 10 CUDA-synced calls), and the max abs difference between replay and an
eager call on five different real windows. Two windows are mean-centred so they hold negative values, because
TimesFM clamps all-positive rows at zero.

  timesfm   runtime._forecast(context, observed, horizon, request_rows=rows), eager FP32, TF32 off
  moirai    runtime._forecast(context, observed, padding, horizon) for equal-length rows, eager FP32
  moirai-owner-compare OUT_DIR   bit-identity of saved MoiraiForecastGraph outputs (moirai_floor_probe.py)

Run on an idle GPU with PYTHONPATH=src:tests:. in .venv-timesfm25 or .venv-moirai2:
  python benchmarks/naive_capture_probe.py timesfm OUT.json data.npz
  python benchmarks/naive_capture_probe.py moirai OUT.json data.npz
"""
import json
import os
import sys
import time
import traceback

model_name = sys.argv[1]
if model_name == 'moirai-owner-compare':
    import torch

    out_dir = sys.argv[2]
    for name in sorted(os.listdir(out_dir)):
        if name.startswith('graph-') and name.endswith('.pt'):
            values = torch.load(os.path.join(out_dir, name))
            reference = torch.load(os.path.join(out_dir, 'default-' + name[len('graph-'):]))
            print(name, json.dumps({'bit_identical': torch.equal(values, reference),
                                    'max_abs': float((values - reference).abs().max())}))
    sys.exit(0)

out_path, data_path = sys.argv[2], sys.argv[3]
os.environ.update(VTSFM_PRECISION='fp32', NVIDIA_TF32_OVERRIDE='0', VTSFM_FORECAST_EXECUTION='eager')

from pathlib import Path  # noqa: E402 (settings must be in the environment before the runtime loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

WARMUPS = 3
WINDOWS = 5
REPEATS = 10
device = torch.device('cuda')
histories = np.asarray(np.load(data_path)['series'], dtype=np.float64)

if model_name == 'timesfm':
    from safetensors.torch import load_file

    from vtsfm.adapters.timesfm25.runtime import TimesFMRuntime
    from vtsfm.adapters.timesfm25.spec import MODEL_ID, MODEL_REVISION

    directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
    runtime = TimesFMRuntime({})
    runtime.model.load_state_dict(load_file(str(directory / 'model.safetensors')))
    runtime.model.cuda().float().eval()
    # (name, request_rows, width, horizon, history length or None, split_linear_any_shape)
    CASES = [('1x512 H96', (1,), 512, 96, None, False),
             ('8x(1)x512 H96 fused', (1,) * 8, 512, 96, None, True),
             ('1x2048 H720', (1,), 2048, 720, None, False),
             ('4x(1)x2048 H720 fused', (1,) * 4, 2048, 720, None, True),
             ('4x(1)x512 H96 ragged 500 fused', (1,) * 4, 512, 96, 500, True)]
elif model_name == 'moirai':
    from uni2ts.model.moirai2 import Moirai2Module

    from vtsfm.adapters.moirai2.runtime import MoiraiRuntime
    from vtsfm.adapters.moirai2.spec import MODEL_ID, MODEL_REVISION

    directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
    runtime = MoiraiRuntime(json.loads((directory / 'config.json').read_bytes()))
    runtime.model.load_state_dict(Moirai2Module.from_pretrained(directory).state_dict(), strict=True)
    runtime.model.to(device='cuda', dtype=torch.float32).eval()
    CASES = [('1x512 H96', 1, 512, 96, None, None), ('8x512 H96', 8, 512, 96, None, None),
             ('1x2048 H720', 1, 2048, 720, None, None), ('3x700 H200', 3, 700, 200, None, None)]
else:
    raise SystemExit(f'unknown model {model_name!r}')
print(model_name, torch.cuda.get_device_name(0), 'tf32', torch.backends.cuda.matmul.allow_tf32, flush=True)


def window(rows, width, length, index):
    """Return [rows, width] FP32 values and a bool mask; windows 3 and 4 are mean-centred (negative values)."""
    values = np.zeros((rows, width))
    for row in range(rows):
        channel = (row + index) % histories.shape[0]
        start = (row * 389 + index * 613 + 97) % (histories.shape[1] - width)
        series = histories[channel, start:start + width]
        values[row] = series - series.mean() if index >= 3 else series
    context = torch.tensor(values, dtype=torch.float32, device=device)
    observed = torch.ones_like(context, dtype=torch.bool)
    if length is not None:
        observed[:, :width - length] = False
        context[:, :width - length] = 0.0
    return context, observed


def call(case, context, observed):
    """Run the runtime's own eager forecast function for one case."""
    if model_name == 'timesfm':
        _, request_rows, _, horizon, _, fused = case
        runtime.split_linear_any_shape = fused
        return runtime._forecast(context, observed, horizon, request_rows=request_rows)
    padding = ~observed
    return runtime._forecast(context, observed, padding, case[3])


class Capture:
    def __init__(self, case, context, observed):
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self.stream):
            self.context, self.observed = context.clone(), observed.clone()
            for _ in range(WARMUPS):
                call(case, self.context, self.observed)
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = call(case, self.context, self.observed)
        self.stream.synchronize()

    def replay(self, context, observed):
        caller = torch.cuda.current_stream(device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            self.context.copy_(context)
            self.observed.copy_(observed)
            self.graph.replay()
            output = self.output.clone()
        caller.wait_stream(self.stream)
        return output


def median_ms(function):
    samples = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return float(np.median(samples))


results = {'model': model_name, 'gpu': torch.cuda.get_device_name(0), 'cases': []}
with torch.inference_mode():
    for case in CASES:
        name, rows, width, horizon, length = case[0], case[1], case[2], case[3], case[4]
        count = sum(rows) if isinstance(rows, tuple) else rows
        record = {'case': name}
        windows = [window(count, width, length, index) for index in range(WINDOWS)]
        record['all_positive'] = [bool((c[o] >= 0).all()) for c, o in windows]
        try:
            eager_first = call(case, *windows[0])
            torch.cuda.synchronize()
            # Name the first host synchronization in the eager path: capture fails on it.
            torch.cuda.set_sync_debug_mode('error')
            try:
                call(case, *windows[0])
                record['host_sync'] = None
            except RuntimeError as sync:
                frames = traceback.extract_tb(sync.__traceback__)
                record['host_sync'] = {'error': str(sync)[:200],
                                       'where': [f'{f.filename.split("site-packages/")[-1]}:{f.lineno} {f.line}' for f in frames[-8:]]}
            finally:
                torch.cuda.set_sync_debug_mode('default')
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
            start = time.perf_counter()
            capture = Capture(case, *windows[0])
            record['capture_s'] = time.perf_counter() - start
            record['graph_allocated_mib'] = (torch.cuda.memory_allocated() - allocated) / 2**20
            differences = []
            for context, observed in windows:
                eager = call(case, context, observed)
                replay = capture.replay(context, observed)
                differences.append({'bit_identical': torch.equal(replay, eager),
                                    'max_abs': float((replay - eager).abs().max()),
                                    'max_rel': float((replay - eager).abs().max() / eager.abs().max().clamp_min(1e-12))})
            # Replaying an older window again must not depend on what ran in between.
            again = capture.replay(*windows[0])
            record['repeat_identical'] = bool(torch.equal(again, eager_first))
            record['windows'] = differences
            record['bit_identical_all'] = all(d['bit_identical'] for d in differences)
            record['max_abs'] = max(d['max_abs'] for d in differences)
            record['eager_ms'] = median_ms(lambda: call(case, *windows[1]))
            record['replay_ms'] = median_ms(lambda: capture.replay(*windows[1]))
            del capture
        except Exception as failure:  # keep the other cases and record exactly where capture broke
            record['error'] = f'{type(failure).__name__}: {str(failure)[:400]}'
            frames = [f for f in traceback.extract_tb(failure.__traceback__)
                      if 'site-packages/torch' not in f.filename or f is traceback.extract_tb(failure.__traceback__)[-1]]
            record['where'] = [f'{f.filename.split("/")[-1]}:{f.lineno} {f.line}' for f in frames[-6:]]
            # torch.cuda.graph's exit error hides the error raised inside the captured body.
            inner = failure.__context__
            if inner is not None:
                inner_frames = traceback.extract_tb(inner.__traceback__)
                record['inner_error'] = f'{type(inner).__name__}: {str(inner)[:300]}'
                record['inner_where'] = [f'{f.filename.split("site-packages/")[-1]}:{f.lineno} {f.line}' for f in inner_frames[-8:]]
            torch.cuda.synchronize()
        finally:
            if model_name == 'timesfm':
                runtime.split_linear_any_shape = False
        torch.cuda.empty_cache()
        results['cases'].append(record)
        print(json.dumps({k: v for k, v in record.items() if k != 'windows'}), flush=True)
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
