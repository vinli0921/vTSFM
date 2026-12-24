"""Which Moirai paddings and horizon roundings keep forecasts exact (input to dynamic-graph shape sharing).

Eager references are runtime._forecast_by_length at the request's own shape (owner detached), FP32, TF32 off,
on MetroPT windows (every second one mean-centred), 1 and 4 rows. Cases:
  convert     how _InferenceMoiraiForecast._convert lays out a width that is not a multiple of 16
  partial     capture at width 500/505/1000 itself, replay after copying all six converted inputs
  shared      capture once at width 512 (or 1024), serve 500/505 (or 1000) by copying the six converted inputs:
              (a) converted at the request's own width, (b) left-padded to the capture width with past_is_pad
  horizon     eager at H versus the prefix of eager at a longer horizon in the same patch count, the same
              number of decode rounds, and one extra round
  leftpad     eager on a history left-padded with past_is_pad=True, observed=False versus eager at its own width
The graph cases use forecast_graph._decode with fixed_attention like forecast_graph._Capture; the rotary tables
are built from the capture's time IDs, so the probe also reports whether a request's time IDs differ.

Run on an idle GPU in .venv-moirai2 with PYTHONPATH=src:tests:.:
  python benchmarks/moirai_padding_probe.py OUT.json data.npz
"""
import json
import os
import sys
import traceback

out_path, data_path = sys.argv[1], sys.argv[2]
os.environ.update(VTSFM_PRECISION='fp32', NVIDIA_TF32_OVERRIDE='0', VTSFM_FORECAST_EXECUTION='eager')

from pathlib import Path  # noqa: E402 (settings must be in the environment before the runtime loads)

from huggingface_hub import snapshot_download  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from uni2ts.model.moirai2 import Moirai2Module  # noqa: E402

from vtsfm.adapters.moirai2.admission import PATCH_SIZE  # noqa: E402
from vtsfm.adapters.moirai2.attention import fixed_attention  # noqa: E402
from vtsfm.adapters.moirai2.forecast_graph import _decode  # noqa: E402
from vtsfm.adapters.moirai2.runtime import MoiraiRuntime  # noqa: E402
from vtsfm.adapters.moirai2.spec import MODEL_ID, MODEL_REVISION  # noqa: E402

INPUTS = 3
device = torch.device('cuda')
directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=['config.json', 'model.safetensors']))
runtime = MoiraiRuntime(json.loads((directory / 'config.json').read_bytes()))
runtime.model.load_state_dict(Moirai2Module.from_pretrained(directory).state_dict(), strict=True)
runtime.model.to(device='cuda', dtype=torch.float32).eval()
histories = np.asarray(np.load(data_path)['series'], dtype=np.float64)
NPT = runtime.model.num_predict_token
print('tf32', torch.backends.cuda.matmul.allow_tf32, torch.cuda.get_device_name(0), 'attention', runtime.attention_mode,
      'num_predict_token', NPT, flush=True)


def window(rows, width, call):
    values = np.zeros((rows, width))
    for row in range(rows):
        channel = (row + call) % histories.shape[0]
        start = (row * 389 + call * 613 + 97) % (histories.shape[1] - width)
        series = histories[channel, start:start + width]
        values[row] = series - series.mean() if call % 2 else series
    return torch.tensor(values, dtype=torch.float32, device=device)


def eager(context, horizon):
    rows, width = context.shape
    observed = torch.ones_like(context, dtype=torch.bool)
    return runtime._forecast_by_length(context, observed, torch.zeros_like(observed), horizon, [width] * rows)


def compare(values, reference):
    difference = (values - reference).abs()
    first = None
    if difference.max() > 0:
        # First differing horizon step, over rows and quantiles.
        first = int(torch.nonzero(difference.amax(dim=(0, 1)) > 0)[0])
    return {'max_abs': float(difference.max()), 'bit_identical': bool(torch.equal(values, reference)),
            'pass_1e-4': bool((difference <= 1e-4 + 1e-4 * reference.abs()).all()), 'first_diff_step': first}


def converted(width, horizon, context, observed, padding):
    """Return _convert's six tensors for these [rows, width] values on the runner for (width, horizon)."""
    runner = runtime._forecast_runner((width, horizon, device), runtime._cached_runner)
    target = context.masked_fill(~observed, 0)
    return runner._convert(PATCH_SIZE, target.unsqueeze(-1), observed.unsqueeze(-1), padding)


class Capture:
    """forecast_graph._Capture, but replays copy all six converted inputs."""

    def __init__(self, rows, width, horizon):
        self.width, self.horizon = width, horizon
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            zeros = torch.zeros((rows, width), device=device)
            ones = torch.ones_like(zeros, dtype=torch.bool)
            self.inputs = converted(width, horizon, zeros, ones, torch.zeros_like(ones))
            tokens = self.inputs[0].shape[1]
            prediction = -(-horizon // PATCH_SIZE)
            self.shape = (rows, (tokens - prediction) * PATCH_SIZE, prediction * PATCH_SIZE)
            self.quantiles = zeros.new_tensor(runtime.model.quantile_levels)
            for _ in range(2):
                _decode(runtime.model, self.inputs, self.quantiles, self.shape)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with fixed_attention(runtime.model, self.inputs):
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = _decode(runtime.model, self.inputs, self.quantiles, self.shape)
            stream.synchronize()
        self.stream = stream

    def replay(self, fields, horizon):
        if any(a.shape != b.shape for a, b in zip(fields, self.inputs)):
            raise ValueError(f'converted shapes {[tuple(f.shape) for f in fields]} differ from the capture '
                             f'{[tuple(f.shape) for f in self.inputs]}')
        time_ids_equal = bool(torch.equal(fields[3], self.inputs[3]))
        caller = torch.cuda.current_stream(device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            for buffer, field in zip(self.inputs, fields):
                buffer.copy_(field)
            self.graph.replay()
            output = self.output[..., :horizon].clone()
        caller.wait_stream(self.stream)
        return output, time_ids_equal

    def close(self):
        self.stream.synchronize()
        self.graph.reset()


def guarded(record, function):
    try:
        record.update(function())
    except Exception as failure:
        record['error'] = f'{type(failure).__name__}: {str(failure)[:300]}'
        record['where'] = [f'{f.filename.split("/")[-1]}:{f.lineno} {f.line}'
                           for f in traceback.extract_tb(failure.__traceback__)[-4:]]
    print(json.dumps(record), flush=True)
    return record


results = {'gpu': torch.cuda.get_device_name(0), 'attention': runtime.attention_mode, 'num_predict_token': NPT, 'cases': []}
with torch.inference_mode():
    # How _convert lays out a partial first patch.
    for width in (500, 505, 512):
        def layout(width=width):
            context = window(1, width, 0)
            ones = torch.ones_like(context, dtype=torch.bool)
            fields = converted(width, 96, context, ones, torch.zeros_like(ones))
            observed = fields[1].reshape(fields[1].shape[0], fields[1].shape[1], -1)
            return {'shapes': [list(f.shape) for f in fields], 'dtypes': [str(f.dtype) for f in fields],
                    'first_token_observed_points': int(observed[0, 0].sum()),
                    'last_context_token_observed_points': int(observed[0, -(-96 // PATCH_SIZE) - 1].sum()),
                    'time_ids_head': fields[3][0, :4].tolist(), 'sample_ids_head': fields[2][0, :4].tolist()}
        results['cases'].append(guarded({'case': 'convert', 'width': width}, layout))

    # Graphs at a partial-patch width itself, and one graph shared across a 16-point bucket.
    for capture_width, widths in ((500, (500,)), (505, (505,)), (512, (500, 505, 512)), (1024, (1000, 1024))):
        for rows in (1, 4):
            try:
                capture = Capture(rows, capture_width, 96)
            except Exception as failure:
                results['cases'].append(guarded({'case': 'capture', 'capture_width': capture_width, 'rows': rows},
                                                lambda failure=failure: (_ for _ in ()).throw(failure)))
                continue
            for width in widths:
                for variant in ('own', 'leftpad'):
                    if variant == 'leftpad' and width == capture_width:
                        continue

                    def run(width=width, variant=variant, capture=capture, rows=rows):
                        checks, same_time = [], []
                        for call in range(INPUTS):
                            context = window(rows, width, call)
                            reference = eager(context, 96)
                            ones = torch.ones_like(context, dtype=torch.bool)
                            if variant == 'own':
                                fields = converted(width, 96, context, ones, torch.zeros_like(ones))
                            else:
                                pad = capture_width - width
                                padded = torch.nn.functional.pad(context, (pad, 0))
                                observed = torch.nn.functional.pad(ones, (pad, 0), value=False)
                                fields = converted(capture_width, 96, padded, observed, ~observed)
                            values, equal = capture.replay(fields, 96)
                            checks.append(compare(values, reference))
                            same_time.append(equal)
                        return {'max_abs': max(c['max_abs'] for c in checks),
                                'bit_identical': all(c['bit_identical'] for c in checks),
                                'pass_1e-4': all(c['pass_1e-4'] for c in checks), 'time_ids_equal': all(same_time)}
                    results['cases'].append(guarded({'case': 'partial' if width == capture_width else 'shared',
                                                     'variant': variant, 'capture_width': capture_width,
                                                     'width': width, 'rows': rows}, run))
            capture.close()
            torch.cuda.empty_cache()

    # Horizons: the prefix of a longer forecast in the same patch count, the same rounds, and one more round.
    def longer(horizon):
        patches = -(-horizon // PATCH_SIZE)
        rounds = -(-patches // NPT)
        return {'same_patches': patches * PATCH_SIZE, 'same_rounds': rounds * NPT * PATCH_SIZE,
                'extra_round': (rounds + 1) * NPT * PATCH_SIZE}
    for width in (512, 2048):
        for horizon in (90, 96, 200, 336, 700):
            for rows in (1, 4):
                for label, target in longer(horizon).items():
                    if target == horizon or target > 1024:
                        continue

                    def run(width=width, horizon=horizon, rows=rows, target=target):
                        checks = []
                        for call in range(INPUTS):
                            context = window(rows, width, call)
                            checks.append(compare(eager(context, target)[..., :horizon], eager(context, horizon)))
                        return {'max_abs': max(c['max_abs'] for c in checks),
                                'bit_identical': all(c['bit_identical'] for c in checks),
                                'pass_1e-4': all(c['pass_1e-4'] for c in checks),
                                'first_diff_step': min((c['first_diff_step'] for c in checks
                                                        if c['first_diff_step'] is not None), default=None)}
                    results['cases'].append(guarded({'case': 'horizon', 'rule': label, 'width': width, 'horizon': horizon,
                                                     'served_horizon': target, 'rows': rows}, run))

    # Longer left padding marked with past_is_pad.
    for width, padded_width in ((512, 1024), (384, 512), (500, 512)):
        for rows in (1, 4):
            def run(width=width, padded_width=padded_width, rows=rows):
                checks = []
                for call in range(INPUTS):
                    context = window(rows, width, call)
                    pad = padded_width - width
                    padded = torch.nn.functional.pad(context, (pad, 0))
                    observed = torch.nn.functional.pad(torch.ones_like(context, dtype=torch.bool), (pad, 0), value=False)
                    values = runtime._forecast(padded, observed, ~observed, 96)
                    checks.append(compare(values, eager(context, 96)))
                return {'max_abs': max(c['max_abs'] for c in checks),
                        'bit_identical': all(c['bit_identical'] for c in checks),
                        'pass_1e-4': all(c['pass_1e-4'] for c in checks)}
            results['cases'].append(guarded({'case': 'leftpad', 'width': width, 'padded_width': padded_width,
                                             'rows': rows}, run))
with open(out_path, 'w') as stream:
    json.dump(results, stream, indent=1)
