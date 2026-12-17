"""Compare the split-linear and full split TimesFM runtimes on one archived input."""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

from benchmarks.run import GpuMonitor, ensure_worker_gpu
from benchmarks.timesfm_compile_gate import TOLERANCE, compare
from benchmarks.timesfm_native_kv import ROOT, _assert_gpu_owned, _source_metadata
from vtsfm.adapters.timesfm25.spec import FLIP_LAYOUT_ENV


def case_from_archive(native_path, name_filter):
    archive = json.loads(native_path.read_bytes())
    matches = [entry for entry in archive['cases'] if name_filter in entry['case']['name']]
    if len(matches) != 1:
        raise ValueError(f'Expected one native case matching {name_filter!r}, got {len(matches)}')
    return matches[0]


def measure(forecasts, samples, *, warmups, timed_calls, rounds, synchronize, check_gpu):
    """Alternate order each round. Keep GPU ownership checks outside each timer."""
    for index in range(rounds):
        for layout in (reversed(forecasts) if index % 2 else forecasts):
            forecast = forecasts[layout]
            check_gpu()
            for _ in range(warmups):
                forecast()
            timings = samples[layout]
            for _ in range(timed_calls):
                check_gpu()
                synchronize()
                start = time.perf_counter_ns()
                output = forecast()
                synchronize()
                timings.append((time.perf_counter_ns() - start) / 1e6)
                del output
                check_gpu()


def run(args, monitor, record):
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / 'tests'))
    from model_integration_support import NativeForecaster
    from vtsfm.adapters.timesfm25.runtime import TimesFMRuntime, _supports_split_linear

    entry = case_from_archive(args.archived_native, args.case_filter)
    case = entry['case']
    histories = [item['target'] for item in case['data']['inputs']]
    if len({len(history) for history in histories}) != 1:
        raise ValueError('This ablation requires equal original history lengths')
    native = NativeForecaster('timesfm25')
    metadata = native.metadata()
    ensure_worker_gpu({'gpu': metadata['runtime']}, monitor.uuid, require_uuid=True)
    expected = native.predict_array(case['data']).copy()
    np.testing.assert_array_equal(expected, np.asarray(entry['expected'], dtype=np.float32))
    config = json.loads((Path(metadata['model_path']) / 'config.json').read_bytes())
    context = torch.as_tensor(histories, device=native.device, dtype=torch.float32)
    horizon = case['data']['parameters']['prediction_length']
    if not _supports_split_linear(context, torch.isfinite(context), horizon):
        raise ValueError('The split-linear arm would fall back to two decodes on this input or device')
    record.update(case=case['name'], geometry=[*context.shape, horizon], native=metadata,
                  archive_sha256=hashlib.sha256(args.archived_native.read_bytes()).hexdigest(),
                  fresh_native_matches_archive=True)
    forecasts = {}
    for layout in ('split', 'split-linear'):
        with patch.dict(os.environ, {FLIP_LAYOUT_ENV: layout}):
            runtime = TimesFMRuntime(config)
        if runtime.compile_scope != 'eager' or runtime.flip_layout != layout:
            raise ValueError(f'Expected the eager {layout} runtime')
        runtime.model.load_state_dict(native.reference.model.state_dict(), strict=True)
        runtime.model.to(device=native.device, dtype=torch.float32).eval()
        forecasts[layout] = partial(runtime.forecast, context, horizon)
    del native

    return compare_arms(forecasts, expected, record, warmups=args.warmups, timed_calls=args.timed_calls,
                        rounds=args.rounds, synchronize=torch.cuda.synchronize,
                        check_gpu=partial(_assert_gpu_owned, monitor, record))


def compare_arms(forecasts, expected, record, *, check_gpu, **timing):
    # Preserve the layout and assembly convention in archived benchmark records.
    arms = record['arms'] = {}
    for layout, forecast in forecasts.items():
        check_gpu()
        parity = compare(forecast().cpu().numpy(), expected)
        arms[f'{layout}-vector-assembly'] = dict(timesfm_flip_layout=layout, parity=parity, pre_parity=parity)
    if not all(arm['parity']['status'] == 'passed' for arm in arms.values()):
        return 3
    samples = {layout: [] for layout in forecasts}
    for layout, times in samples.items():
        arms[f'{layout}-vector-assembly']['direct_samples_ms'] = times
    measure(forecasts, samples, check_gpu=check_gpu, **timing)
    count = timing['timed_calls']
    for layout, forecast in forecasts.items():
        times = samples[layout]
        arm = arms[f'{layout}-vector-assembly']
        arm.update(direct_p50_ms=statistics.median(times),
                   round_p50_ms=[statistics.median(times[i:i+count]) for i in range(0, len(times), count)],
                   post_parity=compare(forecast().cpu().numpy(), expected))
        if arm['post_parity']['status'] != 'passed':
            arm['parity'] = arm['post_parity']
        check_gpu()
        print(layout, arm['post_parity'], round(arm['direct_p50_ms'], 3), flush=True)
    return 0 if all(arm['parity']['status'] == 'passed' for arm in arms.values()) else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archived-native', type=Path, required=True)
    parser.add_argument('--case-filter', default='condenser_water_flow')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timed-calls', type=int, default=100)
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--gpu', type=int, default=0, help='Physical NVML GPU index')
    args = parser.parse_args()
    if min(args.timed_calls, args.rounds) < 1 or min(args.warmups, args.gpu) < 0:
        parser.error('Invalid timing counts or GPU index')
    if os.environ.get(FLIP_LAYOUT_ENV, 'split-linear') not in ('split-linear', 'split'):
        parser.error(f'Invalid {FLIP_LAYOUT_ENV}')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      VTSFM_FORECAST_EXECUTION='eager', VTSFM_TEST_PRECISION='fp32', VTSFM_PRECISION='fp32',
                      NVIDIA_TF32_OVERRIDE='0', HF_HUB_OFFLINE='1')
    record = dict(_source_metadata(), status='failed', warmups=args.warmups,
                  rounds=args.rounds, timed_calls_per_round=args.timed_calls, rtol=TOLERANCE, atol=TOLERANCE,
                  smoke_only=args.timed_calls < 100 or args.rounds < 2,
                  timing='Synchronized runtime.forecast with GPU inputs. Split first, reverse each round.')
    record['revision'] = record['git_revision']
    with args.output.open('x') as handle:
        monitor = GpuMonitor(args.gpu)
        try:
            monitor.assert_idle()
            record['gpu'] = monitor.metadata()
            result = run(args, monitor, record)
            record['status'] = 'passed' if result == 0 else 'parity-failed'
            return result
        except BaseException as error:
            record['error'] = repr(error)
            raise
        finally:
            monitor.close()
            json.dump(record, handle, indent=2, allow_nan=False)
            handle.write('\n')


if __name__ == '__main__':
    raise SystemExit(main())
