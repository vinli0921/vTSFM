"""Whole-recipe timing of the AssetOpsBench conformal anomaly recipe on Toto-2: serial vs batched.

Mirrors docs/calibration-batching.md "Whole-recipe timing". Run one arm per fresh process on an idle GPU:

  python -m benchmarks.wandb_calibration run --arm batched --output DIR
  python -m benchmarks.wandb_calibration run --arm serial --output DIR
  python -m benchmarks.wandb_calibration compare DIR

Needs the ``recipes`` extra in .venv-toto2, an AssetOpsBench checkout at e844f646 with the
conformal-factory patch applied (``python -m vtsfm.recipes.assetops ROOT --apply``), passed as
VTSFM_ASSETOPS_ROOT, and the pinned Toto-2 313M checkpoint in HF_HOME (offline). The timer runs
from entry to ``run_recipe`` through CUDA completion and includes the first model load; input
preparation, artifact writing and the parity comparison are outside it.
"""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'Datadog/Toto-2.0-313m'
MODEL_REVISION = 'a7bab288f5e95f8606f8306f86659357e1c001ef'
FIXTURE_SHA256 = '8073af23ea71fc401aee97fd40b47678a80ad0549eb4153b1eb0ab8dc9b246e2'
VALUES_SHA256 = '3d2f4f8d3959eec792b212c457c1dfd5ace7683a76cbdb54754c8af554b1761a'  # from the doc
TARGET = 'Chiller 6 Supply Temperature'
TRAIN, HOLDOUT = 2048, 96
TOLERANCE = 1e-5


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _snapshot():
    home = Path(os.environ.get('HF_HOME', Path.home() / '.cache/huggingface'))
    path = home / 'hub' / f"models--{MODEL_ID.replace('/', '--')}" / 'snapshots' / MODEL_REVISION
    if not path.is_dir():
        raise FileNotFoundError(f'Pinned Toto checkpoint not cached: {path}')
    return path


def load_series(aob_root):
    """Chiller 6 Supply Temperature: sorted, deduplicated, observed values; last 2,144 points."""
    import numpy as np
    import pandas as pd

    fixture = Path(aob_root) / 'src/couchdb/scenarios_data/shared/iot/chiller_6.json'
    raw = fixture.read_bytes()
    if _sha(raw) != FIXTURE_SHA256:
        raise ValueError(f'Unexpected Chiller 6 fixture {fixture}')
    frame = pd.DataFrame(json.loads(raw))
    frame['timestamp'] = pd.to_datetime(frame['timestamp'])
    frame = frame.sort_values('timestamp', kind='stable').drop_duplicates('timestamp', keep='first')
    frame = frame[frame[TARGET].notna()]
    values = frame[TARGET].to_numpy(dtype=np.float64)[-(TRAIN + HOLDOUT):]
    if len(values) != TRAIN + HOLDOUT:
        raise ValueError(f'Only {len(values)} observed values')
    return pd.Series(values, name=TARGET), _sha(np.ascontiguousarray(values).tobytes()), _sha(raw)


class _NvmlPeak:
    """Peak device memory used on the GPU, sampled every 20 ms in a thread."""

    def __init__(self, index=0):
        import pynvml
        pynvml.nvmlInit()
        self._nvml, self._handle = pynvml, pynvml.nvmlDeviceGetHandleByIndex(index)
        self.peak, self._stop = 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used)
            time.sleep(0.02)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def _assert_gpu_idle(index):
    pids = subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-compute-apps=pid', '--format=csv,noheader'],
                                   text=True).split()
    if pids:
        raise RuntimeError(f'Selected GPU is occupied by processes {pids}; use an idle GPU')


def run(args):
    if os.environ.get('NVIDIA_TF32_OVERRIDE') != '0':
        raise SystemExit('Set NVIDIA_TF32_OVERRIDE=0 (FP32, TF32 disabled)')
    aob = Path(os.environ['VTSFM_ASSETOPS_ROOT'])
    sys.path.insert(0, str(aob / 'src'))
    import numpy as np
    import torch
    from servers.tsfm.engine import composition
    from sktime.forecasting.conformal import ConformalIntervals
    from vtsfm.recipes.conformal import BatchedConformalIntervals
    from vtsfm.recipes.toto import TotoCalibrationBatcher

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.18, 0)
    _assert_gpu_idle(args.gpu)
    y, values_sha, fixture_sha = load_series(aob)
    recipe = {'task': 'tsfm_anomaly_detection', 'method': 'conformal',
              'estimator': {'sktime_class': 'sktime.forecasting.toto2.Toto2Forecaster',
                            'params': {'model_path': str(_snapshot()), 'seed': 0, 'decode_block_size': None,
                                       'device': 'cuda'}},
              'conformal': {'coverage': 0.9}, 'fh': list(range(1, HOLDOUT + 1))}
    base = (ConformalIntervals if args.arm == 'serial'
            else partial(BatchedConformalIntervals, batch_predict=TotoCalibrationBatcher(), batch_size=64))
    captured = {}

    def factory(forecaster):  # keep the conformal object so residuals/intervals can be compared afterwards
        ci = base(forecaster)
        predict_interval = ci.predict_interval

        def recording(*a, **k):
            captured['intervals'] = predict_interval(*a, **k)
            return captured['intervals']
        ci.predict_interval = recording
        captured['ci'] = ci
        return ci

    records = []
    store = type('Store', (), {'put': staticmethod(lambda collection, value: records.append(collection))})()
    torch.cuda.synchronize()
    with _NvmlPeak(args.gpu) as nvml:
        started = time.perf_counter()
        result = composition.run_recipe(store, y, recipe, conformal_factory=factory)
        torch.cuda.synchronize()
        wall = time.perf_counter() - started
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    residuals = captured['ci'].residuals_matrix_.to_numpy(dtype=np.float64)
    intervals = captured['intervals'].to_numpy(dtype=np.float64)
    np.save(out / f'{args.arm}-residuals.npy', residuals)
    np.save(out / f'{args.arm}-intervals.npy', intervals)
    labels = result.get('labels') if isinstance(result, dict) else None
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    record = {
        'arm': args.arm, 'wall_s': wall, 'status': 'ok', 'commit': commit,
        'assetops_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=aob, text=True).strip(),
        'model': MODEL_ID, 'checkpoint': MODEL_REVISION, 'fixture_sha256': fixture_sha,
        'values_sha256': values_sha, 'values_match_doc': values_sha == VALUES_SHA256,
        'train': TRAIN, 'holdout': HOLDOUT, 'coverage': 0.9, 'seed': 0, 'decode_block_size': None,
        'batch_size': 64 if args.arm == 'batched' else None, 'allocator_fraction': 0.18,
        'labels': labels, 'anomaly_indices': result.get('anomaly_indices_head') if isinstance(result, dict) else None,
        'n_anomalies': result.get('n_anomalies') if isinstance(result, dict) else None,
        'result_keys': sorted(result) if isinstance(result, dict) else None,
        'residuals_shape': list(residuals.shape), 'residuals_nan': int(np.isnan(residuals).sum()),
        'residuals_sha256': _sha(np.nan_to_num(residuals, nan=-1e300).tobytes()),
        'intervals_shape': list(intervals.shape), 'intervals_sha256': _sha(intervals.tobytes()),
        'peak_nvml_mib': nvml.peak / 2**20, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'store_puts': records,
    }
    (out / f'{args.arm}.json').write_text(json.dumps(record, indent=2, default=str) + '\n')
    print(json.dumps({k: record[k] for k in ('arm', 'wall_s', 'n_anomalies', 'values_match_doc', 'peak_nvml_mib')}))


def compare_arrays(a, b, tolerance=TOLERANCE):
    """Serial vs batched values: NaN positions must match and every other entry must be finite."""
    import numpy as np

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    result = {'shape_equal': a.shape == b.shape, 'nan_mask_equal': False, 'nonfinite': None,
              'max_abs_error': None, 'exact': False, 'allclose': False}
    if not result['shape_equal']:
        return result
    nan = np.isnan(a)
    result['nan_mask_equal'] = bool((nan == np.isnan(b)).all())
    compared = ~(nan | np.isnan(b))
    finite = np.isfinite(a[compared]) & np.isfinite(b[compared])
    result['nonfinite'] = int((~finite).sum())
    if not result['nan_mask_equal'] or result['nonfinite']:
        return result
    diff = np.abs(a[compared] - b[compared])
    result['max_abs_error'] = float(diff.max()) if diff.size else 0.0
    result['exact'] = bool((diff == 0).all())
    result['allclose'] = bool(np.allclose(a[compared], b[compared], rtol=tolerance, atol=tolerance))
    return result


def compare(args):
    import numpy as np

    out = Path(args.output)
    arms = {arm: json.loads((out / f'{arm}.json').read_text()) for arm in ('serial', 'batched')}
    report = {'labels_equal': arms['serial']['labels'] == arms['batched']['labels']
              and arms['serial']['anomaly_indices'] == arms['batched']['anomaly_indices'],
              'speedup': arms['serial']['wall_s'] / arms['batched']['wall_s'], 'tolerance': TOLERANCE}
    for name in ('residuals', 'intervals'):
        a, b = (np.load(out / f'{arm}-{name}.npy') for arm in ('serial', 'batched'))
        report[name] = compare_arrays(a, b)
    errors = [report[n]['max_abs_error'] for n in ('residuals', 'intervals')]
    # None (not 0) when either array could not be compared, so a broken run never looks exact.
    report['max_abs_error'] = None if None in errors else max(errors)
    report['parity'] = 'pass' if report['labels_equal'] and all(report[n]['allclose'] for n in ('residuals', 'intervals')) \
        else 'fail'
    (out / 'parity.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--arm', choices=('serial', 'batched'), required=True)
    r.add_argument('--output', required=True)
    r.add_argument('--gpu', type=int, default=0,
                   help='Physical GPU index for NVML and the idle check; set CUDA_VISIBLE_DEVICES to match')
    r.set_defaults(func=run)
    c = sub.add_parser('compare')
    c.add_argument('output')
    c.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
