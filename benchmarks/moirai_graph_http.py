"""Compare whole-forecast replay and eager FP32 on Chiller 6 condenser water flow.

Run with the Moirai environment and pass the five-signal accuracy manifest
to --cases. Each arm uses a fresh HTTP server and one scheduled request.
"""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
from statistics import median, quantiles
import sys
import time
import traceback

from benchmarks.model_performance import measure_requests
from benchmarks.run import GpuMonitor, OwnedProcesses, ensure_port_free, ensure_worker_gpu, memory, wait_ready
from benchmarks.timesfm_graph_http import (
    OWNERSHIP_METHOD, ROOT, _GuardedMonitor, _StartupSession, _reference, _rpc, _sources,
)
from benchmarks.timesfm_native_kv import _sha, _write
from benchmarks.toto_graph_http import _comparison, _with_ids
from vtsfm.adapters.moirai2.spec import FORECAST_GRAPH_ENV, FORECAST_GRAPH_SHAPE, MOIRAI_ATTENTION_ENV
from vtsfm.cli import build_vllm_command

ORDERS = (('eager', 'graph'), ('graph', 'eager'), ('eager', 'graph'))
CASE = 'signal-chiller_6-condenser_water_flow-c512-h96'
# Hash only the data, since the outer HTTP payload contains a model-specific ID.
DATA_SHA256 = '016bc63308808649c7c31ea3e2a1628c328a57dee01d5c065669d282b3fe5f09'


def encode(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode()


def cases(path):
    from model_integration_support import validate_cases

    document = json.loads(path.read_bytes())
    entries = document['cases'] if isinstance(document, dict) else document
    original, = validate_cases('moirai2', [item for item in entries if item['name'] == CASE])
    if sha256(encode(original['data'])).hexdigest() != DATA_SHA256:
        raise ValueError('The Chiller request differs from the previous TimesFM and Toto graph runs')

    def variant(label):
        return _with_ids({'name': CASE + '-' + label, 'data': original['data']}, label)

    values = variant('values')
    history = values['data']['inputs'][1]['target']
    history[:] = [-0.75 * v + 0.23 for v in history]
    permuted = variant('permuted')
    permuted['data']['inputs'].reverse()
    short = variant('h33')
    short['data']['parameters']['prediction_length'] = 33
    ragged = variant('ragged')
    del ragged['data']['inputs'][2]['target'][0]
    return validate_cases('moirai2', [original, values, permuted, short, ragged])


def server(args, mode):
    command, env = build_vllm_command(
        adapter='moirai2', backend='vtsfm', benchmark=True, port=args.port,
        max_num_seqs=1, forecast_execution='eager', forecast_precision='fp32',
        moirai_forecast_graph=mode == 'graph')
    if (env.get(FORECAST_GRAPH_ENV) == '1') != (mode == 'graph'):
        raise AssertionError('The launcher did not select the requested Moirai execution mode')
    if (env[MOIRAI_ATTENTION_ENV] != 'univariate' or env.get('VTSFM_FORECAST_BATCH_ROWS', '0') != '0'
            or command[command.index('--max-num-seqs') + 1] != '1'):
        raise AssertionError('Both modes require one independent slot and univariate attention')
    if '--no-async-scheduling' not in command:
        command.append('--no-async-scheduling')
    command += ['--gpu-memory-utilization', '0.35']
    return command, env


def routes(before, after, graph, count=1, fallback=False):
    expected = {'graph_replays': count if graph and not fallback else 0,
                'fallbacks': count if graph and fallback else 0, 'capture_attempts': 0}
    delta = {name: after[name] - before[name] for name in expected}
    if delta != expected:
        raise AssertionError(f'Unexpected execution path {delta}, expected {expected}')
    delta['calls'] = after['calls'] - before['calls']
    return delta


def point(args, owner, monitor, native, mode, repetition):
    import requests

    graph = mode == 'graph'
    root = args.output / f'repetition-{repetition}-{mode}'
    root.mkdir()
    url = f'http://127.0.0.1:{args.port}'
    record = dict(mode=mode, repetition=repetition, status='running', geometry=FORECAST_GRAPH_SHAPE,
                  parity={}, routes={}, route_deltas={}, measurements={})
    child = guard = None
    stopped = False

    def stop():
        nonlocal stopped
        if child is not None and not stopped:
            owner.stop(child)
            stopped = True

    def payload(case):
        return encode({'model': native['model_id'], 'task': 'plugin', 'data': case['data']})

    try:
        command, env = server(args, mode)
        record['command'] = command
        record['worker_environment'] = {k: env.get(k) for k in (
            FORECAST_GRAPH_ENV, MOIRAI_ATTENTION_ENV, 'VTSFM_FORECAST_EXECUTION', 'VTSFM_PRECISION',
            'VTSFM_FORECAST_BATCH_ROWS', 'NVIDIA_TF32_OVERRIDE')}
        monitor.assert_idle()
        ensure_port_free('127.0.0.1', args.port)
        with requests.Session() as control, requests.Session() as client:
            control.trust_env = client.trust_env = False
            start = time.perf_counter()
            child = owner.spawn(command, env, root.name)
            guard = _GuardedMonitor(monitor, child, record)
            wait_ready(child, url, _StartupSession(control, guard), timeout=args.startup_timeout)
            record['startup_ready_s'] = time.perf_counter() - start
            config = record['worker_config'] = memory(control, url, 'vllm', 'config')
            ensure_worker_gpu(config, monitor.uuid)
            if config['cuda_matmul_allow_tf32'] or config['float32_matmul_precision'] != 'highest':
                raise AssertionError('The serving worker must use FP32 without TF32')
            record['startup_worker_memory'] = memory(control, url, 'vllm', 'stats')
            record['startup_sampled_device_bytes'] = guard.used()

            def snapshot():
                return _rpc(control, url, 'bench_moirai_forecast')

            last = record['routes']['ready'] = snapshot()
            if (last['mode'] != ('cuda-graph' if graph else 'eager')
                    or last['capture_attempts'] != int(graph) or last['graph_replays'] or last['fallbacks']
                    or graph and not isinstance(last.get('setup'), dict)):
                raise AssertionError(f'Unexpected route at readiness {last}')

            request_ids = []

            def send(data):
                if guard.failure:
                    raise RuntimeError(guard.failure)
                identity = f'moirai-graph-http-r{repetition}-{mode}-{len(request_ids)}'
                response = client.post(url + '/pooling', data=data, timeout=60,
                    headers={'Content-Type': 'application/json', 'X-Request-Id': identity})
                response.raise_for_status()
                body = response.json()
                if body.get('request_id') != 'pooling-' + identity:
                    raise AssertionError('Unexpected or stale request ID')
                request_ids.append(body['request_id'])
                return body

            def check(label, entry, *, fallback=False, new_ids=False):
                nonlocal last
                case = _with_ids(entry['case'], label) if new_ids else entry['case']
                data = payload(case)
                guard.assert_owned()
                t0 = time.perf_counter()
                body = send(data)
                took = time.perf_counter() - t0
                guard.assert_owned()
                _write(root / f'{label}-request.json', json.loads(data))
                _write(root / f'{label}-response.json', body)
                state = record['routes'][label] = snapshot()
                record['route_deltas'][label] = routes(last, state, graph, fallback=fallback)
                last = state
                record['parity'][label] = dict(_comparison(body, case, entry['expected']), elapsed_wall_s=took)

            original, values, permuted, short, ragged = native['cases']
            check('A', original)
            check('B-values', values)
            check('C-order', permuted)
            check('shape-fallback', short, fallback=True)
            check('ragged-fallback', ragged, fallback=True)
            check('A-after-fallback', original, new_ids=True)
            data = payload(original['case'])
            record['timed_payload_sha256'] = sha256(data).hexdigest()
            arm = record['measurements']['1'] = dict(clients=1, route_before_warmup=snapshot())
            arm['worker_memory_before_warmup'] = memory(control, url, 'vllm', 'reset')
            guard.assert_owned()
            _write(root / 'point.json', record)
            measured = measure_requests(url, data, FORECAST_GRAPH_SHAPE[0], requests=args.requests, clients=1,
                warmups=args.warmups, monitor=guard, request=send, cancel=stop,
                record_path=root / 'requests-c1.json',
                metadata=dict(payload_form='json', payload_sha256=record['timed_payload_sha256']))
            if measured['status'] != 'passed' or measured['completed'] != args.requests:
                raise RuntimeError('Incomplete timing trial')
            arm['worker_memory_after_timing'] = memory(control, url, 'vllm', 'stats')
            last = arm['route_after_timing'] = snapshot()
            arm['route_delta_warmup_and_timed'] = routes(
                arm['route_before_warmup'], last, graph, count=args.requests + args.warmups)
            arm['measurement'] = {k: v for k, v in measured.items() if k not in ('samples', 'nvml_samples')}
            latencies = [s['latency_s'] * 1000 for s in measured['samples']]
            if len(latencies) > 1:
                arm['measurement']['p99_ms'] = quantiles(latencies, n=100, method='inclusive')[-1]
            check('A-after-timing-c1', original, new_ids=True)
            guard.assert_owned()
            record.update(status='ok', successful_http_request_ids=request_ids)
    except BaseException as error:
        record.update(status='error', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        try:
            stop()
            record['owned_server_stopped'] = stopped or child is None
            if guard is not None and not record['gpu_ownership']['foreign_pids']:
                monitor.wait_idle()
                record['gpu_idle_after_cleanup'] = True
        except BaseException as error:
            record.update(status='error', cleanup_error=repr(error))
            raise
        finally:
            _write(root / 'point.json', record)
    return record


def summarize(points):
    """Divide median throughputs from the same payload and three trials per arm."""
    if [(p['repetition'], p['mode']) for p in points] != [
            (i, mode) for i, order in enumerate(ORDERS, 1) for mode in order]:
        raise AssertionError('Expected all paired HTTP trials in the planned order')
    if len({p['timed_payload_sha256'] for p in points}) != 1:
        raise AssertionError('The request differed across timing trials')
    timings = {}
    for mode in ORDERS[0]:
        measured = [p['measurements']['1']['measurement'] for p in points if p['mode'] == mode]
        timings[mode] = {field: median(r[field] for r in measured)
            for field in ('request_per_s', 'p50_ms', 'p95_ms', 'p99_ms', 'peak_resident_gpu_bytes')
            if field in measured[0]}
    timings['speedup'] = timings['graph']['request_per_s'] / timings['eager']['request_per_s']
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--requests', type=int, default=100)
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--port', type=int, default=18579)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--startup-timeout', type=float, default=240)
    args = parser.parse_args()
    if (min(args.requests, args.warmups) < 1 or args.gpu < 0 or not 1 <= args.port <= 65535
            or not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0):
        parser.error('Invalid GPU, port, startup timeout or request counts')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / 'tests'))
    os.environ.pop(FORECAST_GRAPH_ENV, None)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
        NVIDIA_TF32_OVERRIDE='0', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4',
        PYTHONUNBUFFERED='1', VTSFM_PRECISION='fp32', VTSFM_TEST_PRECISION='fp32',
        VTSFM_FORECAST_EXECUTION='eager', VTSFM_MOIRAI_ATTENTION='univariate',
        PYTHONPATH=os.pathsep.join([str(ROOT / 'src'), str(ROOT / 'tests'), str(ROOT)]))
    selected = cases(args.cases)
    record = dict(_sources(), probe_sha256=_sha(Path(__file__)), status='running', orders=ORDERS,
        ownership_method=OWNERSHIP_METHOD, points=[], smoke_only=args.requests < 100,
        timing_boundary='One HTTP client, one vLLM slot, pre-encoded JSON through response decode. '
                        'Startup, warmups, parity checks and counter reads excluded.',
        provenance=dict(case=CASE, source=selected[0].get('provenance'), manifest_sha256=_sha(args.cases),
                        input_data_sha256=DATA_SHA256, attention='univariate', precision='fp32'))
    monitor = None

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    original = signal.signal(signal.SIGTERM, terminate)
    try:
        monitor = GpuMonitor(args.gpu)
        monitor.assert_idle()
        record['gpu'] = monitor.metadata()
        _write(args.output / 'manifest.json', record)
        with OwnedProcesses(args.output) as owner:
            env = dict(os.environ, VLLM_PLUGINS='')
            env.pop(MOIRAI_ATTENTION_ENV, None)
            reference = _reference(args, owner, monitor, selected, env, adapter='moirai2')
            record['native_runtime'] = reference['runtime']
            for repetition, order in enumerate(ORDERS, start=1):
                for mode in order:
                    result = point(args, owner, monitor, reference, mode, repetition)
                    record['points'].append(result)
                    _write(args.output / 'manifest.json', record)
                    print(mode, repetition, result['measurements']['1']['measurement']['request_per_s'], flush=True)
        timings = summarize(record['points'])
        record.update(status='ok', timings=timings)
        print(json.dumps(timings), flush=True)
    except BaseException as error:
        record.update(status='error', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        signal.signal(signal.SIGTERM, original)
        try:
            if monitor is not None:
                monitor.close()
        finally:
            _write(args.output / 'manifest.json', record)


if __name__ == '__main__':
    main()
