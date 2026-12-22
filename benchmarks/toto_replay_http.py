"""Reproduce the Toto W1/W3 comparison of FastAPI, eager fusion and three replay modes."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess

from benchmarks.common import percentile
from benchmarks.engines import run
from benchmarks.run import GpuMonitor, OwnedProcesses
from benchmarks.timesfm_graph_http import _reference
from vtsfm.adapters import get_adapter
from vtsfm.adapters.toto2.graph_config import FUSED_GRAPH_SHAPES


GRAPHS = {'graph1': (1, 2048, 96), 'graph': (4, 2048, 96), 'fused': 'fused'}
ORDERS = (
    ('fused', 'graph', 'graph1', 'vtsfm', 'fastapi'),
    ('fastapi', 'vtsfm', 'fused', 'graph1', 'graph'),
    ('graph', 'graph1', 'fastapi', 'vtsfm', 'fused'),
)
SEED = 53_751
# These include the scheduled arrivals, input IDs and encoded request hashes.
W3_80_PLANS = (
    'ca27f293def045d61a4746c62debdcad7f375189c5c476a811d9bbdef19af1ca',
    '4a5fcbaaa4ee01c4654920fafac93b71ad007eb1447e360a2e1a299fa65d6a1f',
    '53a04f4db520747a788901ed7903125388b682c0ce3366031f695c99159766c0',
)


def load_cases(path):
    doc = json.loads(path.read_bytes())
    names = doc['workloads']['w3']
    if doc['adapter'] != 'toto2' or names != doc['workloads']['w1'] or len(set(names)) != 4:
        raise ValueError('Expected the four Toto Chiller 6 cases shared by W1 and W3')
    inputs = {case['name']: case['data'] for case in doc['cases']}
    cases = {name: {'name': name, 'data': inputs[name]} for name in names}
    point, = run.configurations({'w3': names}, rates=[80.])
    for number, expected in enumerate(W3_80_PLANS, 1):
        arrivals, _ = run.trace(point, cases, get_adapter('toto2').model_id, 100, number, SEED)
        plan = [{k: v for k, v in row.items() if k != 'encoded'} for row in arrivals]
        if run._sha(run._bytes(plan)) != expected:
            raise ValueError(f'W3-80 round {number} differs from the published schedule or inputs')
    return cases


def replayed_requests(arm, point):
    """Each timed request has one series. A single replay can serve several requests."""
    before, after = (point[key]['graph'] for key in ('worker_before', 'worker_after'))
    shape = GRAPHS[arm]
    fused = shape == 'fused'
    shapes = FUSED_GRAPH_SHAPES if fused else (shape,)
    rows = {'x'.join(map(str, dims)): dims[0] for dims in shapes}
    for state in (before, after):
        if (state['mode'] != 'cuda-graph' or state['shape'] != (None if fused else list(shape))
                or state['capture_attempts'] != len(rows) or state['replays_by_shape'].keys() != rows.keys()
                or sum(state['replays_by_shape'].values()) != state['graph_replays']):
            raise ValueError(f'Unexpected {arm} graph counters')
    calls = {k: after['replays_by_shape'][k] - before['replays_by_shape'][k] for k in rows}
    misses = after['fallbacks'] - before['fallbacks']
    if min(*calls.values(), misses) < 0 or not before['setup'] or before['setup'] != after['setup']:
        raise ValueError('Graph capture or counters changed unexpectedly during timing')
    covered = sum(rows[k] * calls[k] for k in rows)
    uncovered = point['completed'] - covered
    if fused:
        if misses or uncovered:
            raise ValueError('Fused replay must cover every timed request without fallback')
    else:
        low, high = (2, 4) if shape[0] == 1 else (1, 3)
        if not low * misses <= uncovered <= high * misses:
            raise ValueError('Fixed graph fallback counts do not match the batch sizes')
    return covered


def summarize(arm, points):
    latencies, setups = [], []
    replayed = 0
    for point in points:
        if (point['status'] != 'passed' or point['failed'] or point['rejected'] or point['parity_failures']
                or point['offered'] != point['completed'] or len(point['samples']) != point['completed']):
            raise ValueError('Incomplete or failed HTTP trial')
        key = 'latency_s' if point['load'] == 'sequential' else 'sojourn_s'
        for sample in point['samples']:
            if sample['series'] != 1 or sample['untimed_parity']['compared_values'] != 864:
                raise ValueError('Expected one series with 96 steps and nine quantiles')
            latencies.append(sample[key] * 1000)
        if arm in GRAPHS:
            replayed += replayed_requests(arm, point)
            setups.append(point['worker_before']['graph']['setup']['seconds'])
    return dict(completed=len(latencies), replayed_requests=replayed,
                req_s=len(latencies) / sum(p['elapsed_wall_s'] for p in points),
                p95_ms=percentile(latencies, .95), p99_ms=percentile(latencies, .99),
                peak_nvml_mib=max(p['peak_resident_gpu_bytes'] for p in points) / 2**20,
                setup_s=median(setups) if setups else None)


def compare(args, cases, monitor):
    spec = get_adapter('toto2')
    workloads = {'w1': list(cases), 'w3': list(cases)}
    orders = ORDERS[:1] if args.smoke else ORDERS
    with OwnedProcesses(args.output) as owner:
        native = _reference(args, owner, monitor, list(cases.values()),
                            dict(run.environment(args), VLLM_PLUGINS=''), adapter='toto2')
    refs = {entry['case']['name']: entry['expected'] for entry in native['cases']}
    trials = defaultdict(list)
    plans = {}
    for number, order in enumerate(orders, 1):
        for arm in order:
            engine = 'fastapi' if arm == 'fastapi' else 'vtsfm-whole'
            directory = args.output / f'round-{number}-{arm}'
            record = run.run_http(args, engine, directory, monitor, cases, workloads, spec.model_id,
                                  refs, number, toto_forecast_graph=GRAPHS.get(arm))
            if record['status'] != 'passed' or len(record['points']) != len(args.rates) + 1:
                raise RuntimeError(f'Failed trial in {directory}: {record.get("error", "see server.json")}')
            for entry in record['points']:
                name = entry['directory']
                point = json.loads((directory / name / 'point.json').read_bytes())
                expected = plans.setdefault((number, name), point['plan_sha256'])
                if point['plan_sha256'] != expected or point['completed'] != args.requests:
                    raise ValueError(f'Unmatched traffic in {directory / name}')
                trials[arm, name].append(point)
    return [dict(arm=arm, point=name, **summarize(arm, points))
            for (arm, name), points in trials.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True, help='Toto manifest from benchmarks.engines.workloads')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--smoke', action='store_true', help='Run eight requests per point in one short round')
    parser.set_defaults(adapter='toto2', payload_form='json', seed=SEED, timeout=180, startup_timeout=180,
                        nsys=None, diagnostic=False)
    args = parser.parse_args()
    args.precision = 'fp32'
    args.fuse_horizons = args.fuse_contexts = False
    args.output = args.output.resolve()
    args.requests = 8 if args.smoke else 100
    args.rates = (80., 320.) if args.smoke else (10., 20., 40., 80., 160., 320.)
    cases = load_cases(args.cases)
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=run.ROOT):
        raise RuntimeError('Use a clean checkout for the benchmark')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=run.ROOT, text=True).strip()
    for key in list(os.environ):
        if key.startswith(('VTSFM_', 'VLLM_')):
            del os.environ[key]
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    args.output.mkdir(parents=True, exist_ok=False)
    monitor = GpuMonitor(args.gpu)
    try:
        summary = dict(commit=revision, gpu=monitor.metadata(), smoke_only=args.smoke, seed=SEED,
                       requests=args.requests, rates=args.rates, model_revision=get_adapter('toto2').model_revision)
        summary['pooled'] = compare(args, cases, monitor)
        monitor.assert_idle()
        run._write(args.output / 'summary.json', summary)
    finally:
        monitor.close()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
