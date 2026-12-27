"""Make an admission-checked, CPU-only workload manifest for the cross-engine benchmark."""

import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
from unittest.mock import patch


CHILLER_PATH = 'src/couchdb/scenarios_data/shared/iot/chiller_6.json'
ASSETOPS_COMMIT = 'e844f6468c6c68b328022e7ca8e31da140842cc7'
CHILLER_SHA256 = '8073af23ea71fc401aee97fd40b47678a80ad0549eb4153b1eb0ab8dc9b246e2'
ADAPTERS = ('timesfm25', 'toto2', 'moirai2')
LONG_WORKLOAD_ADAPTERS = ('timesfm25', 'moirai2')
CONTEXT = 2048
# W6 replays the mixed bursts of benchmarks.continuous: 16 offers every 250 ms.
W6_BURST_SIZE = 16
W6_BURST_INTERVAL_S = .25


def _geometry(case, policy):
    inputs = case['data']['inputs']
    settings = case['data']['parameters']
    lengths = [len(item['target']) for item in inputs]
    cost = policy.forecast_cost(len(inputs), max(lengths), settings['prediction_length'])
    policy.DEFAULT_LIMITS.validate_request(cost)
    return {**asdict(cost), 'context_lengths': lengths, 'quantile_levels': settings['quantile_levels']}


def chiller_cases(adapter, path, batch_cap):
    import numpy as np

    from benchmarks.nsight import workload
    from vtsfm.adapters import get_adapter

    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != CHILLER_SHA256:
        raise ValueError(f'Unexpected Chiller 6 fixture SHA256 {digest}; expected {CHILLER_SHA256}')
    # Override only the file path. This keeps the same parser and sort order
    # when the fixture is available without the full AssetOpsBench checkout.
    with patch.object(workload, 'data_path', return_value=path):
        source = workload.load_series()
    if not len(source) or not np.isfinite(source).all():
        raise ValueError('Chiller 6 supply temperature must provide finite history values')

    patch_size = get_adapter(adapter).execution_capabilities.input_patch_size
    provenance = {
        'repository': 'IBM/AssetOpsBench', 'commit': ASSETOPS_COMMIT, 'path': CHILLER_PATH,
        'sha256': digest, 'bytes': len(content), 'selected_column': workload.TARGET,
        'prepared_target_sha256': hashlib.sha256(np.asarray(source, dtype='<f8').tobytes()).hexdigest(),
        'usable_target_count': len(source),
        'history_policy': 'Sort timestamps, keep first timestamp occurrence, drop missing target values, then cast history to FP32',
        'window_builder': 'benchmarks.nsight.workload.windows',
        'observed_future_labels_scored': False,
    }

    def one(name, rows, **kwargs):
        histories, _, tiled = workload.windows(source, rows, CONTEXT, **kwargs)
        inputs = [{'item_id': f'chiller6/supply-temperature/{name}/row-{i}', 'target': row.tolist()}
                  for i, row in enumerate(histories)]
        return {
            'name': name, 'source': 'chiller6',
            'data': {'inputs': inputs, 'parameters': {'prediction_length': workload.HORIZON,
                                                      'quantile_levels': workload.LEVELS}},
            'provenance': {'window_options': kwargs, 'uses_tiled_source': tiled,
                           'observed_future_labels_scored': False},
        }

    batch1 = [one(f'chiller6-b1-c2048-{index}', 1, stride=1, offset=index * patch_size)
              for index in range(4)]
    return batch1, one(f'chiller6-b{batch_cap}-c2048', batch_cap), provenance


def metropt_burst_cases(data_dir):
    """Return the four mixed-size cases of the continuous batching benchmark in case order."""
    from benchmarks.continuous import _cases as continuous_cases

    cases = continuous_cases(data_dir, 4)
    for case in cases:
        inputs = case['data']['inputs']
        shape = (len(inputs), len(inputs[0]['target']), case['data']['parameters']['prediction_length'])
        case.update(name='metropt-b{}-c{}-h{}'.format(*shape), source='metropt',
                    provenance={**case['provenance'], 'uses_tiled_source': False,
                                'window_builder': 'benchmarks.continuous._cases, B{}/C{}/H{} case'.format(*shape)})
    return cases


def mixed_burst_schedule(count, names):
    """Return W6 offer times in seconds and case names, fixed before any timing."""
    from benchmarks.continuous import arrival_offsets, case_indices

    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError('W6 needs the four distinct mixed MetroPT cases')
    offsets = arrival_offsets(count, 'bursty', burst_size=W6_BURST_SIZE, burst_interval=W6_BURST_INTERVAL_S)
    return offsets, [names[index] for index in case_indices(count, 'bursty', len(names))]


def metropt_long_cases(data_dir, batch_cap):
    import numpy as np

    from benchmarks.model_evaluation import _assetops_data
    from benchmarks.prepare_data import COLUMNS

    long_horizon = metropt_burst_cases(data_dir)[-1]
    histories, observed, timestamps, provenance = _assetops_data(data_dir)
    sweep = []
    for context in (512, 2048, 7168):
        name = f'metropt-b{batch_cap}-c{context}-h96'
        inputs, windows = [], []
        for row in range(batch_cap):
            channel = row % histories.shape[0]
            origin = histories.shape[1] - 1024 - 67 * row
            start = origin - context
            indices = np.arange(start, origin) % histories.shape[1]
            item_id = f'mp_1/{COLUMNS[channel][0]}/{name}/row-{row}'
            inputs.append({'item_id': item_id, 'target': histories[channel, indices].tolist()})
            windows.append({'item_id': item_id, 'channel': channel, 'virtual_start': start, 'origin': origin,
                            'last_history_time': timestamps[origin - 1], 'uses_tiled_source': start < 0,
                            'forward_filled_values': int((~observed[indices]).sum())})
        sweep.append({
            'name': name, 'source': 'metropt', 'provenance': {
                'windows': windows, 'uses_tiled_source': any(row['uses_tiled_source'] for row in windows),
                'history_policy': 'Actual prepared MetroPT histories at C512/C2048. At C7168, repeat the '
                                  'prepared timeline cyclically to fill the larger request shape.',
                'observed_future_labels_scored': False,
            },
            'data': {'inputs': inputs, 'parameters': {'prediction_length': 96,
                                                      'quantile_levels': [level / 10 for level in range(1, 10)]}},
        })
    return long_horizon, sweep, provenance


def metropt_mixed_cases(data_dir):
    """Small mixed-shape requests at H96: the #53 offered-load shapes, not its original trace."""
    from benchmarks.model_evaluation import _assetops_data
    from benchmarks.prepare_data import COLUMNS

    histories, _, timestamps, provenance = _assetops_data(data_dir)
    cases = []
    for number, contexts in enumerate(((512,), (512, 512), (1024,) * 4, (2048,), (384, 512))):
        name = f'metropt-mixed-{number}-b{len(contexts)}-c{"-".join(map(str, sorted(set(contexts))))}-h96'
        origin = histories.shape[1] - 1024 - 67 * number
        inputs = [{'item_id': f'mp_1/{COLUMNS[row][0]}/{name}/row-{row}',
                   'target': histories[row, origin - context:origin].tolist()}
                  for row, context in enumerate(contexts)]
        cases.append({
            'name': name, 'source': 'metropt',
            'provenance': {'origin': origin, 'last_history_time': timestamps[origin - 1],
                           'uses_tiled_source': False, 'observed_future_labels_scored': False},
            'data': {'inputs': inputs, 'parameters': {'prediction_length': 96,
                                                      'quantile_levels': [level / 10 for level in range(1, 10)]}},
        })
    return cases, provenance


def _timesfm_launch_policies(cases, limits):
    """Check launch limits for both modes and verify block admission for each case alone."""
    from vtsfm.cli import build_vllm_command
    from vtsfm.stepping import BlockRequest, CONTINUOUS_ENV, plan_block_calls

    modes = {}
    for label, block in (('whole', False), ('block', True)):
        command, env = build_vllm_command(
            adapter='timesfm25', max_num_seqs=4, forecast_batch_rows=16,
            forecast_queue_limit=128, continuous_batching=block,
            forecast_execution='eager', forecast_precision='fp32',
        )
        if '--no-async-scheduling' not in command:
            command.append('--no-async-scheduling')
        modes[label] = {
            'worker': command[command.index('--worker-cls') + 1],
            'scheduler': command[command.index('--scheduler-cls') + 1] if block else 'vLLM V1 standard',
            'max_num_seqs': int(command[command.index('--max-num-seqs') + 1]),
            'forecast_batch_rows': int(env['VTSFM_FORECAST_BATCH_ROWS']),
            'forecast_queue_limit': int(command[command.index('--max-num-queued-reqs') + 1]),
            'async_scheduling': False, 'continuous_batching': env.get(CONTINUOUS_ENV) == '1',
        }
        if json.loads(env['VTSFM_FORECAST_LIMITS']) != asdict(limits):
            raise ValueError(f'TimesFM {label} launch policy differs from the request-admission policy')

    for case in cases:
        shape = case['geometry']
        rows, context, horizon = shape['rows'], shape['context'], shape['horizon']
        request = BlockRequest(case['name'], rows, (context, horizon), shape['work_units'] // rows)
        plans = plan_block_calls(
            [request], max_rows=limits.max_execution_rows, max_work=limits.max_execution_work,
            fusion_rows=modes['block']['forecast_batch_rows'],
        )
        if plans != ((case['name'],),):
            raise ValueError(f'{case["name"]} cannot be scheduled as one standalone TimesFM block request')
        shape['forecast_blocks'] = (horizon + 127) // 128
        shape['block_persistent_kv_bytes'] = rows * ((context + 31) // 32 + 4 * ((horizon - 1) // 128)) * 409600
    return modes


def build_manifest(adapter, chiller_path, data_dir=None, *, mixed_w3=False):
    if adapter not in ADAPTERS:
        raise ValueError(f'Unknown issue #51 adapter {adapter!r}')
    policy = importlib.import_module(f'vtsfm.adapters.{adapter}.admission')
    limits = policy.DEFAULT_LIMITS
    batch_cap = limits.max_request_rows
    batch1, large, provenance = chiller_cases(adapter, chiller_path, batch_cap)
    cases = [*batch1, large]
    same_batch1_names = [case['name'] for case in batch1]
    workloads = {'w1': same_batch1_names, 'w2': [large['name']], 'w3': same_batch1_names}
    sources = {'chiller6': provenance}
    omitted = {}
    long_workloads = ('w4', 'w5') if adapter in LONG_WORKLOAD_ADAPTERS else ()
    if data_dir is not None:
        from benchmarks.model_evaluation import _assetops_data

        mixed = metropt_burst_cases(data_dir)
        sources['metropt'] = _assetops_data(data_dir)[3]
        if long_workloads:
            long_horizon, sweep, sources['metropt'] = metropt_long_cases(data_dir, batch_cap)
            cases.extend([long_horizon, *sweep])
            workloads['w4'] = [long_horizon['name']]
            workloads['w5'] = [case['name'] for case in sweep]
            # W4 and W6 share the B2/C512/H1024 case. Keep one copy in the manifest.
            mixed[-1] = long_horizon
            cases.extend(mixed[:-1])
        else:
            cases.extend(mixed)
        workloads['w6'] = [case['name'] for case in mixed]
    else:
        omitted = {key: 'Prepared MetroPT fixture not supplied' for key in (*long_workloads, 'w6')}

    if mixed_w3:
        if data_dir is None:
            raise ValueError('Mixed-shape W3 requires the prepared MetroPT fixture')
        mixed, sources['metropt'] = metropt_mixed_cases(data_dir)
        cases.extend(mixed)
        workloads['w3'] = [case['name'] for case in mixed]

    for case in cases:
        case['geometry'] = _geometry(case, policy)
    worst = policy.forecast_cost(limits.max_request_rows, limits.max_context, limits.max_horizon)
    limits.validate_launch(limits.max_scheduled_requests, worst)
    mode_policies = _timesfm_launch_policies(cases, limits) if adapter == 'timesfm25' else {}
    return {
        'adapter': adapter, 'cases': cases, 'workloads': workloads, 'omitted_workloads': omitted,
        'provenance': sources, 'admission': asdict(limits), 'launch_policies': mode_policies,
        'notes': {
            'w1': 'One outstanding HTTP request. Cycle the four cases in order.',
            'w2': f'One request with {batch_cap} rows at the measured adapter cap for all engines, including native.',
            'w3': ('Five mixed request shapes with a common seeded open-loop arrival schedule.' if mixed_w3 else
                   'Use the same four input cases as W1 with a common seeded open-loop arrival schedule.'),
            'w4': 'Long-horizon HTTP comparison. B2/C512/H1024 as in the TimesFM continuous benchmark.',
            'w5': f'Memory sweep at admitted {batch_cap} rows per request. C7168 inputs reuse the prepared timeline.',
            'w6': (f'Mixed sizes. {W6_BURST_SIZE} offers every {W6_BURST_INTERVAL_S * 1000:g} ms without waiting '
                   'for replies, in the case order of the bursty schedule in benchmarks.continuous.'),
            'metrics': 'Serving workload only. No future labels or forecast accuracy are scored.',
        },
    }


def main():
    from benchmarks.nsight import workload

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True, choices=ADAPTERS)
    parser.add_argument('--out', required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--chiller-file', type=Path, help='Pinned AssetOpsBench chiller_6.json')
    source.add_argument('--assetops-root', type=Path, help='AssetOpsBench checkout (default AOB_ROOT)')
    parser.add_argument('--data-dir', type=Path,
                        help='Prepared MetroPT fixture for W6, mixed W3 and the TimesFM/Moirai W4/W5 cases')
    parser.add_argument('--mixed-w3', action='store_true',
                        help='Replace the W3 cases with five mixed MetroPT request shapes (needs --data-dir)')
    args = parser.parse_args()
    if args.mixed_w3 and args.data_dir is None:
        parser.error('--mixed-w3 requires --data-dir')
    path = args.chiller_file or (args.assetops_root / CHILLER_PATH if args.assetops_root else workload.data_path())
    manifest = build_manifest(args.adapter, path, args.data_dir, mixed_w3=args.mixed_w3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as output:
        output.write(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(args.out.resolve())


if __name__ == '__main__':
    main()
