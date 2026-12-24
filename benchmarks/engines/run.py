"""Matched independent-native and HTTP forecasts for the TSFM serving comparison."""

from collections import Counter
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict
import argparse
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from uuid import uuid4

from benchmarks.common import percentile
from benchmarks.continuous import ROOT, replay
from benchmarks.run import GpuMonitor, OwnedProcesses, Sampler, ensure_port_free, wait_ready
from vtsfm.adapters import get_adapter
from vtsfm.stepping import PREFILL_GROUP_STEPS_ENV
from benchmarks.engines import triton
from benchmarks.engines.workloads import ADAPTERS, mixed_burst_schedule


sys.path.insert(0, str(ROOT / 'tests'))
from model_integration_support import QUANTILES, compare_response, wire_data  # noqa: E402

ENGINES = ('vtsfm-whole', 'vtsfm-continuous', 'fastapi', 'ray', 'triton')
MOIRAI_UNIVARIATE_ENGINE = 'vtsfm-moirai-univariate'
# Whole forecasts at the adapter's wider eager FP32 admission ceiling (more slots and rows).
WIDE_ENGINE = 'vtsfm-whole-wide'
# The same ceiling with every fusion option the adapter supports, so both arms can share one session.
FUSED_ENGINE = 'vtsfm-whole-wide-fused'
FUSED_OPTIONS = {'toto2': ('horizons', 'contexts'), 'moirai2': ('horizons',), 'timesfm25': ('horizons',)}
# Ray Serve tuned for mixed traffic: 16 requests per batch at the same wider row limit,
# and equal shapes grouped anywhere in a batch instead of only neighbours.
RAY_WIDE_ENGINE = 'ray-wide'
RAY_ENGINES = ('ray', RAY_WIDE_ENGINE)
# Triton with the same request, row and grouping policy as ray-wide.
TRITON_WIDE_ENGINE = 'triton-wide'
VTSFM_ENGINES = (*ENGINES[:2], MOIRAI_UNIVARIATE_ENGINE, WIDE_ENGINE, FUSED_ENGINE)
BASE64_ENGINES = (*VTSFM_ENGINES, 'fastapi')
COMPILED_ENGINE = 'triton-compiled'
RATES = (5., 10., 20., 40., 80., 160.)
TRACE_VARIABLES = ('VTSFM_FORECAST_BATCH_TRACE', 'VTSFM_CONTINUOUS_TRACE', 'VTSFM_ROUTING_TRACE', 'VTSFM_NVTX')


def _write(path, data):
    partial = path.with_suffix(path.suffix + '.tmp')
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    partial.replace(path)


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _bytes(payload):
    return json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()


def _forecast_body(model, case, payload_form):
    if payload_form == 'base64':
        data, sent = wire_data(case['data'], 'b64')
        if sent != 'b64':
            raise ValueError('Compact base64 payload requires equal-length finite series with item_ids')
    elif payload_form == 'json':
        data, _ = wire_data(case['data'], 'json')
    else:
        raise ValueError(f'Unsupported payload form: {payload_form!r}')
    return _bytes({'model': model, 'task': 'plugin', 'data': data})


def _owned(pid, root_pid):
    # Check the parent chain because a child can start a new process group.
    visited = set()
    while pid > 1 and pid not in visited:
        if pid == root_pid:
            return True
        visited.add(pid)
        try:
            if os.getpgid(pid) == root_pid:
                return True
            fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
            pid = int(fields[1])
        except (OSError, ValueError, IndexError):
            return False
    return False


class ServingMonitor:
    """Record GPU conflicts without sending a signal to another workload."""

    def __init__(self, monitor, child):
        self.monitor = monitor
        self.child = child
        self.checks = 0
        self.conflicts = []

    def used(self):
        self.checks += 1
        nvml, gpu = self.monitor.nvml, self.monitor.gpu
        processes = list(nvml.nvmlDeviceGetComputeRunningProcesses(gpu))
        try:
            processes.extend(nvml.nvmlDeviceGetGraphicsRunningProcesses(gpu))
        except nvml.NVMLError_NotSupported:
            pass
        foreign = sorted({p.pid for p in processes if not _owned(p.pid, self.child.pid)})
        if foreign:
            evidence = {'time': time.time(), 'foreign_pids': foreign}
            if not self.conflicts or self.conflicts[-1]['foreign_pids'] != foreign:
                self.conflicts.append(evidence)
        return self.monitor.used()

    def verify(self):
        self.used()
        if self.conflicts:
            raise RuntimeError(f'Foreign GPU processes recorded: {self.conflicts}')

    def cpu_ticks(self):
        """Read CPU ticks for each server process and all its threads."""
        usage = {}
        for entry in Path('/proc').iterdir():
            if not entry.name.isdecimal() or not _owned(int(entry.name), self.child.pid):
                continue
            try:
                fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
                # Include starttime in the key because Linux can reuse a PID.
                usage[(int(entry.name), int(fields[19]))] = int(fields[11]) + int(fields[12])
            except (OSError, IndexError, ValueError):
                continue
        return usage


class _StartupSession:
    def __init__(self, session, monitor):
        self.session, self.monitor = session, monitor

    def get(self, *args, **kwargs):
        self.monitor.verify()
        return self.session.get(*args, **kwargs)


class EngineProcesses(OwnedProcesses):
    """Let the owned Ray driver stop its replica before signaling its process group."""

    def __init__(self, directory, ray_runtime):
        super().__init__(directory)
        self.ray_runtime = ray_runtime

    def stop(self, child):
        if self.ray_runtime is not None and (self.ray_runtime / 'launch.json').is_file():
            (self.ray_runtime / 'stop').touch()
            with suppress(subprocess.TimeoutExpired):
                child.wait(timeout=60)
        super().stop(child)



def configurations(workloads, native=False, *, rates=RATES):
    for workload, names in workloads.items():
        group = workload.upper()
        if workload == 'w3':
            for rate in rates:
                yield dict(workload=group, case_group=group, names=names, rate=rate, load='poisson')
        elif workload == 'w5':
            for name in names:
                yield dict(workload=group, case_group=name, names=[name], rate=None, load='sequential')
        else:
            # The independent native arm has no HTTP queue. It runs the same cases one call at a time.
            load = 'sequential' if native else {'w4': 'burst', 'w6': 'mixed-burst'}.get(workload, 'sequential')
            yield dict(workload=group, case_group=group, names=names, rate=None, load=load)


def trace(point, cases, model, requests_count, round_index, seed, *, payload_form='json'):
    """Build a repeatable request schedule from the workload, round and seed."""
    names = point['names']
    rng = random.Random(seed + 1_000_003 * round_index)
    offset = 0.
    # W6 fixes the mixed case order for every engine, including sequential native calls.
    bursts, mixed = mixed_burst_schedule(requests_count, names) if point['case_group'] == 'W6' else (None, None)
    arrivals, payload_cases = [], []
    for index in range(requests_count):
        if index and point['load'] == 'poisson':
            offset += rng.expovariate(point['rate'])
        elif point['load'] == 'burst':
            offset = index / 1000
        elif point['load'] == 'mixed-burst':
            offset = bursts[index]
        name = mixed[index] if mixed else names[index % len(names)]
        case = deepcopy(cases[name])
        for item in case['data']['inputs']:
            item['item_id'] += f'/r{round_index}/{point["case_group"]}/{index}'
        encoded = _forecast_body(model, case, payload_form)
        arrivals.append(dict(case=name, item_ids=[i['item_id'] for i in case['data']['inputs']],
                             offset_s=None if point['load'] == 'sequential' else offset,
                             series=len(case['data']['inputs']), payload_sha256=_sha(encoded), encoded=encoded))
        payload_cases.append(case)
    return arrivals, payload_cases


def mem_metrics(reset=False):
    import torch

    torch.cuda.synchronize()
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def fastapi_app():
    from native_forecast_server import create_app

    app = create_app()

    @app.get('/issue51/memory')
    def memory(reset: bool = False):
        return mem_metrics(reset)

    return app


def native_comparison(values, expected, case):
    import numpy as np

    np.testing.assert_allclose(values, expected, rtol=1e-4, atol=1e-4)
    absolute = np.abs(values.astype(np.float64) - expected)
    return dict(case=case['name'], series=len(values), prediction_length=values.shape[2],
                quantile_levels=list(QUANTILES), compared_values=values.size, rtol=1e-4, atol=1e-4,
                max_abs_error=float(absolute.max()),
                max_rel_error=float((absolute / np.maximum(np.abs(expected), 1e-12)).max()))


def point_directory(point):
    return f"{point['case_group'].replace('/', '-')}" + (f"-{point['rate']:g}" if point['rate'] else '')


def measure(directory, point, cases, model, args, round_index, monitor, memory, *,
            native=None, url=None, control=None, engine=None, stop=None, reference=None):
    """Time one workload and check each completed forecast against the native reference.

    Encode requests and warm up the model before timing. Stop the timer before
    comparing forecast values. Keep partial samples if the run stops early.
    """
    directory.mkdir()
    payload_form = args.payload_form if engine in BASE64_ENGINES else 'json'
    arrivals, payloads = trace(point, cases, model, args.requests, round_index, args.seed,
                               payload_form=payload_form)
    plan = [{key: value for key, value in a.items() if key != 'encoded'} for a in arrivals]
    _write(directory / 'plan.json', plan)
    result = {'status': 'failed', 'plan_sha256': _sha(_bytes(plan)), **point}
    responses, raw_ids = {}, {}
    prefix = f"i51-r{round_index}-{point_directory(point)}"
    triton_frames = None
    if engine.startswith('triton'):
        triton_frames = [triton.wire_body(f'{prefix}-{index}', case, adapter=args.adapter) for index, case in enumerate(payloads)]

    def send(session, identity, data, encoded, index=None):
        if engine.startswith('triton'):
            prepared = triton_frames[index] if index is not None else None
            status, body = triton.send(session, url, identity, data, args.timeout, adapter=args.adapter, prepared=prepared)
        else:
            response = session.post(url + '/pooling', data=encoded, timeout=args.timeout,
                headers={'Content-Type': 'application/json', 'X-Request-Id': identity})
            status = response.status_code
            try:
                body = response.json()
            except ValueError:
                body = {'error': response.text[:1000]}
        if status == 200:
            if not isinstance(body, dict) or not isinstance(body.get('request_id'), str):
                raise ValueError('Missing server-issued HTTP response ID')
            raw_ids[identity] = body.get('native_request_id', body['request_id'])
            if engine == 'fastapi':
                body = {**body, 'request_id': f'pooling-{identity}'}
        return status, body

    def check(body, identity, case):
        if body.get('request_id') != f'pooling-{identity}':
            raise ValueError('HTTP request identity did not round-trip')
        if len(body.get('data', {}).get('predictions', [])) != len(case['data']['inputs']):
            raise ValueError('HTTP returned the wrong row count')

    try:
        # Warm every W6 shape once. Other workloads keep their first three requests.
        first = {case['name']: index for index, case in reversed(list(enumerate(payloads)))}
        warmups = sorted(first.values()) if point['case_group'] == 'W6' else range(min(3, len(payloads)))
        for index in warmups:
            case = payloads[index]
            if native is not None:
                native_comparison(native.predict_array(case['data']), reference[case['name']], case)
            else:
                identity = f'{prefix}-warm-{index}'
                status, body = send(control, identity, case, arrivals[index]['encoded'])
                if status != 200:
                    raise ValueError(f'Warmup HTTP {status}: {str(body)[:500]}')
                check(body, identity, case)
                compare_response(body, case, reference[case['name']])
        monitor.verify()
        result['worker_before'] = memory(True)
        result['warmed_resident_gpu_bytes'] = monitor.used()
        cpu_before = monitor.cpu_ticks() if args.nsys else None
        if point['load'] == 'sequential' or native is not None:
            samples = result['samples'] = []
            offered = 0
            elapsed = None
            sampler = Sampler(monitor)
            try:
                with sampler:
                    started = time.perf_counter()
                    try:
                        for index, (case, arrival) in enumerate(zip(payloads, arrivals, strict=True)):
                            identity = f'{prefix}-{index}'
                            offset = arrival['offset_s']
                            if offset is not None:
                                wait = started + offset - time.perf_counter()
                                if wait > 0:
                                    time.sleep(wait)
                            sample = dict(index=index, request_id=identity, case=case['name'], series=arrival['series'],
                                          sojourn_s=None)
                            t0 = time.perf_counter()
                            if offset is not None:
                                sample.update(offset_s=offset, dispatch_lag_s=max(0., t0 - started - offset),
                                              submitted_s=t0 - started)
                            offered += 1
                            try:
                                if native is not None:
                                    responses[identity] = native.predict_array(case['data'])
                                    sample.update(status='passed', http_status=None)
                                else:
                                    status, body = send(control, identity, case, arrival['encoded'], index)
                                    sample['http_status'] = status
                                    if status == 200:
                                        check(body, identity, case)
                                        sample['status'] = 'passed'
                                        responses[identity] = body
                                    else:
                                        sample.update(status='rejected' if status in (429, 503) else 'failed',
                                                      error=str(body)[:1000])
                            except Exception as error:
                                sample.update(status='failed', error=repr(error), http_status=sample.get('http_status'))
                            ended = time.perf_counter()
                            sample['latency_s'] = ended - t0
                            if offset is not None:
                                sample.update(sojourn_s=ended - started - offset, completed_s=ended - started)
                            samples.append(sample)
                    finally:
                        elapsed = time.perf_counter() - started
            finally:
                if elapsed is not None:
                    counts = Counter(sample['status'] for sample in samples)
                    result.update(offered=offered, completed=counts['passed'], rejected=counts['rejected'],
                                  failed=counts['failed'], elapsed_wall_s=elapsed, nvml_samples=sampler.samples,
                                  peak_resident_gpu_bytes=max((reading[1] for reading in sampler.samples),
                                                              default=None))
        else:
            import requests

            def submit(identity, encoded):
                index = int(identity.rsplit('-', 1)[1])
                with requests.Session() as session:
                    session.trust_env = False
                    code, body = send(session, identity, payloads[index], encoded, index)
                if code == 200:
                    responses[identity] = body
                return code, body

            result.update(replay(url, arrivals, model=model, request_prefix=prefix, send=submit,
                                 monitor=monitor, timeout=args.timeout, cancel=stop,
                                 record_path=directory / 'interrupted.json'))
        if cpu_before:
            cpu_after = monitor.cpu_ticks()
            shared = cpu_before.keys() & cpu_after.keys()
            if shared:
                seconds = sum(cpu_after[key] - cpu_before[key] for key in shared) / os.sysconf('SC_CLK_TCK')
                result['server_cpu'] = dict(execution_seconds=seconds, stable_processes=len(shared),
                    same_processes=cpu_before.keys() == cpu_after.keys(),
                    per_completion_ms=seconds * 1000 / result['completed'] if result['completed'] else None)
        monitor.verify()
        result['worker_after'] = memory(False)
        if point['load'] == 'poisson':
            times = [sample['sojourn_s'] for sample in result['samples'] if sample['status'] == 'passed']
            result['slo_met'] = len(times) == args.requests and percentile(times, .99) <= .5
        parity_fail = 0
        for sample, case in zip(result['samples'], payloads, strict=True):
            if sample['status'] != 'passed':
                continue
            identity = sample['request_id']
            output = responses[identity]
            sample['response_request_id'] = raw_ids.get(identity)
            sample['response_item_ids'] = (plan[sample['index']]['item_ids'] if native is not None
                else [item.get('item_id') for item in output['data']['predictions']])
            try:
                sample['untimed_parity'] = (native_comparison(output, reference[case['name']], case)
                    if native is not None else compare_response(output, case, reference[case['name']]))
            except Exception as error:
                parity_fail += 1
                sample['parity_error'] = repr(error)
        result['parity_failures'] = parity_fail
        result['status'] = 'passed' if not (result['failed'] or parity_fail) else 'failed'
        result['timing_boundary'] = ('Direct FIFO scheduled offer through synchronized native array'
            if native is not None and point['load'] == 'poisson'
            else 'Python forecast input through synchronized native array' if native is not None
            else 'pre-encoded HTTP submission through decoded reply; offered-to-reply also recorded for open-loop')
        result['request_per_s'] = result['completed'] / result['elapsed_wall_s']
        result['series_per_s'] = (sum(s['series'] for s in result['samples'] if s['status'] == 'passed')
                                 / result['elapsed_wall_s'])
    except (KeyboardInterrupt, SystemExit) as error:
        result.update(status='failed', interrupted=True, error=repr(error))
        raise
    except Exception as error:
        result.update(status='failed', error=repr(error))
        if monitor.conflicts:
            raise
    finally:
        _write(directory / 'point.json', result)
    print(json.dumps(dict(engine=engine, round=round_index, workload=point['case_group'],
                          rate=point['rate'], status=result['status'], completed=result.get('completed'),
                          req_s=result.get('request_per_s'), slo=result.get('slo_met'), error=result.get('error'))),
          flush=True)
    return {**point, 'directory': directory.name, 'status': result['status']}


def engine_order(engines, number, counterbalance=False):
    """Order engines for a round: rotate by one, or run each odd round's order backwards in the next."""
    engines = list(engines)
    if not counterbalance:
        rotate = (number - 1) % len(engines)
        return engines[rotate:] + engines[:rotate]
    rotate = (number - 1) // 2 * (len(engines) // 2) % len(engines)
    order = engines[rotate:] + engines[:rotate]
    return order if number % 2 else order[::-1]


def environment(args):
    env = os.environ.copy()
    # Import server modules as benchmarks.engines.* so triton.py cannot shadow
    # the installed Triton compiler when Torch or vLLM imports it.
    env.update(PYTHONPATH=os.pathsep.join(map(str, (ROOT / 'src', ROOT / 'tests', ROOT))),
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               NVIDIA_TF32_OVERRIDE='1' if args.precision == 'tf32' else '0', TRITON_DEFAULT_FP_FUSION='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES=str(args.gpu), VTSFM_TEST_ADAPTER=args.adapter, VTSFM_TEST_PRECISION=args.precision,
               VTSFM_FORECAST_EXECUTION='eager', VTSFM_PRECISION=args.precision,
               HF_HUB_OFFLINE='1', PYTHONUNBUFFERED='1',
               RAY_USAGE_STATS_ENABLED='0', RAY_SERVE_LOG_TO_STDERR='1')
    # Clear inherited options so the baseline cannot enable optimizations by accident.
    for key in tuple(env):
        if key.startswith('VTSFM_') and key not in {
            'VTSFM_TEST_ADAPTER', 'VTSFM_TEST_PRECISION', 'VTSFM_FORECAST_EXECUTION', 'VTSFM_PRECISION',
        }:
            env.pop(key)
    return env


def native_pass(args, output, workloads, cases, model, monitor):
    import numpy as np
    from model_integration_support import NativeForecaster

    monitor.assert_idle()
    start = time.perf_counter()
    native = NativeForecaster(args.adapter)
    metadata = native.metadata()
    metadata['model_startup_s'] = time.perf_counter() - start
    guarded = ServingMonitor(monitor, SimpleNamespace(pid=os.getpid()))
    reference, errors = {}, {}
    for name, case in cases.items():
        try:
            reference[name] = native.predict(case['data'])
        except Exception as error:
            errors[name] = repr(error)
    _write(output / 'native-reference.json', {'metadata': metadata, 'forecasts': reference, 'errors': errors})
    arrays = {name: np.asarray(values, dtype=np.float32) for name, values in reference.items()}
    for number in range(1, args.rounds + 1):
        directory = output / f'round-{number}-native'
        directory.mkdir()
        points = []
        for point in configurations(workloads, native=True, rates=args.rates):
            if set(point['names']) <= arrays.keys():
                points.append(measure(directory / point_directory(point), point, cases, model, args, number, guarded,
                                      mem_metrics, native=native, engine='native', reference=arrays))
        _write(directory / 'server.json', dict(engine='native', round=number, directory=directory.name,
            status='passed' if not errors and all(p['status'] == 'passed' for p in points) else 'partial',
            settings=metadata, points=points, ownership=dict(checks=guarded.checks, foreign_processes=guarded.conflicts)))


def run_http(args, engine, directory, monitor, cases, workloads, model, reference, number, *,
             toto_forecast_graph=None):
    timesfm_mode = getattr(args, 'timesfm_forecast_mode', None)
    moirai_graph = getattr(args, 'moirai_forecast_graph', None)
    if moirai_graph is not None and (engine not in VTSFM_ENGINES or args.adapter != 'moirai2'):
        raise ValueError('--moirai-forecast-graph requires a Moirai vTSFM engine')
    if timesfm_mode is not None and (engine not in VTSFM_ENGINES or args.adapter != 'timesfm25'):
        raise ValueError('--timesfm-forecast-mode requires a TimesFM vTSFM engine')
    import requests
    from benchmarks.run import memory, ensure_worker_gpu
    from vtsfm.cli import build_vllm_command

    if toto_forecast_graph is not None and (engine != 'vtsfm-whole' or args.adapter != 'toto2'):
        raise ValueError('Toto replay requires the Toto whole-forecast engine')

    directory.mkdir()
    monitor.assert_idle()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    ensure_port_free('127.0.0.1', port)
    url = f'http://127.0.0.1:{port}'
    env = environment(args)
    if engine == COMPILED_ENGINE:
        workloads = {name: names for name, names in workloads.items() if name in ('w1', 'w3')}
        cases = {name: cases[name] for name in dict.fromkeys(name for names in workloads.values() for name in names)}
    spec = get_adapter(args.adapter)
    wide = engine in (WIDE_ENGINE, FUSED_ENGINE)
    limits = spec.eager_fp32_admission_ceiling if wide else spec.admission_limits
    cap, slots = limits.max_execution_rows, limits.max_scheduled_requests
    settings = dict(precision=args.precision, execution='eager', TF32_override=env['NVIDIA_TF32_OVERRIDE'],
                    attention='upstream',
                    max_active_slots=1, max_model_rows=cap, benchmark_gpu_uuid=monitor.uuid)
    if engine in BASE64_ENGINES:
        settings['payload_form'] = args.payload_form
    ray_runtime = None
    if engine not in VTSFM_ENGINES and args.baseline_fast_scaling:
        env['VTSFM_BENCH_NATIVE_FAST_SCALING'] = settings['native_fast_scaling'] = '1'
    if engine in VTSFM_ENGINES:
        continuous = engine == 'vtsfm-continuous'
        limits_file = None
        if wide:
            limits_file = directory / 'forecast-limits.json'
            _write(limits_file, asdict(limits))
        command, plugin = build_vllm_command(adapter=args.adapter, port=port, benchmark=True,
            max_num_seqs=slots, forecast_batch_rows=cap, forecast_queue_limit=128, forecast_limits=limits_file,
            continuous_batching=continuous, forecast_execution='eager', forecast_precision=args.precision,
            toto_forecast_graph=toto_forecast_graph, timesfm_forecast_mode=timesfm_mode,
            moirai_forecast_graph=moirai_graph or False)
        if moirai_graph is not None:
            from vtsfm.adapters.moirai2.spec import FORECAST_GRAPH_ENV as MOIRAI_GRAPH_ENV

            # Experimental: dynamic captures repeated call shapes on the scheduled slots.
            env[MOIRAI_GRAPH_ENV] = plugin[MOIRAI_GRAPH_ENV]
            env['NVIDIA_TF32_OVERRIDE'] = plugin['NVIDIA_TF32_OVERRIDE']
            settings['moirai_forecast_graph'] = moirai_graph
        if timesfm_mode is not None:
            from vtsfm.adapters.timesfm25.graph_config import FORECAST_MODE_ENV

            # Experimental: dense-dynamic captures repeated call layouts on the scheduled slots.
            env[FORECAST_MODE_ENV] = plugin[FORECAST_MODE_ENV]
            env['NVIDIA_TF32_OVERRIDE'] = plugin['NVIDIA_TF32_OVERRIDE']
            settings['timesfm_forecast_mode'] = timesfm_mode
        if toto_forecast_graph is not None:
            from vtsfm.adapters.toto2.graph_config import GRAPH_SHAPE_ENV
            from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV

            env[GRAPH_SHAPE_ENV] = plugin[GRAPH_SHAPE_ENV]
            env[UNIT_SCALING_ENV] = plugin[UNIT_SCALING_ENV]
            settings['toto_forecast_graph'] = env[GRAPH_SHAPE_ENV]
        for key in ('VTSFM_ADAPTER', 'VTSFM_FORECAST_LIMITS', 'VTSFM_FORECAST_BATCH_ROWS',
                    'VTSFM_MOIRAI_ATTENTION', 'VTSFM_TIMESFM_FLIP_LAYOUT', 'VTSFM_CONTINUOUS_BATCHING', 'VLLM_PLUGINS',
                    'VLLM_USE_V2_MODEL_RUNNER', 'VLLM_SERVER_DEV_MODE'):
            if key in plugin:
                env[key] = plugin[key]
        if args.adapter == 'moirai2':
            settings['attention'] = 'univariate' if engine == MOIRAI_UNIVARIATE_ENGINE else 'upstream'
            env['VTSFM_MOIRAI_ATTENTION'] = settings['attention']
        if args.adapter == 'timesfm25':
            settings['timesfm_flip_layout'] = env['VTSFM_TIMESFM_FLIP_LAYOUT']
        for key in TRACE_VARIABLES:
            env.pop(key, None)
        # environment() drops inherited VTSFM options, so set these explicitly.
        fused = FUSED_OPTIONS[args.adapter] if engine == FUSED_ENGINE else ()
        env['VTSFM_FUSE_HORIZONS'] = '1' if args.fuse_horizons or 'horizons' in fused else '0'
        env['VTSFM_FUSE_CONTEXTS'] = '1' if args.fuse_contexts or 'contexts' in fused else '0'
        if args.toto_unit_scaling is not None:
            env['VTSFM_TOTO_FAST_UNIT_SCALING'] = args.toto_unit_scaling
        if getattr(args, 'moirai_request_split', False):
            env['VTSFM_MOIRAI_REQUEST_SPLIT'] = '1'  # experimental (#151): linear layers per request
        if getattr(args, 'toto_request_split', False):
            env['VTSFM_TOTO_REQUEST_SPLIT'] = '1'  # experimental (#145): linear layers per request
        if args.trace_calls and not continuous:
            env['VTSFM_FORECAST_BATCH_TRACE'] = str((directory / 'calls.jsonl').resolve())
        if '--no-async-scheduling' not in command:
            command.append('--no-async-scheduling')
        command += ['--gpu-memory-utilization', '.35', '--mm-processor-cache-gb', '0']
        launch_keys = ('VTSFM_CONTINUOUS_BATCHING', 'VTSFM_FORECAST_EXECUTION', 'VTSFM_PRECISION',
                       'VTSFM_FORECAST_BATCH_ROWS', 'VTSFM_FORECAST_LIMITS', 'VLLM_USE_V2_MODEL_RUNNER',
                       'NVIDIA_TF32_OVERRIDE', 'TRITON_DEFAULT_FP_FUSION', 'VTSFM_TIMESFM_FORECAST_MODE',
                       'VTSFM_MOIRAI_ATTENTION', 'VTSFM_TIMESFM_FLIP_LAYOUT', 'VTSFM_FUSE_HORIZONS',
                       'VTSFM_FUSE_CONTEXTS', 'VTSFM_TOTO_FAST_UNIT_SCALING', 'VTSFM_MOIRAI_REQUEST_SPLIT',
                       'VTSFM_TOTO_REQUEST_SPLIT', 'VTSFM_MOIRAI_FORECAST_GRAPH')
        if args.diagnostic:
            trace_var = 'VTSFM_CONTINUOUS_TRACE' if continuous else 'VTSFM_FORECAST_BATCH_TRACE'
            env[trace_var] = str(directory / 'execution-trace.jsonl')
        settings.update(max_active_slots=slots, forecast_batch_rows=cap, forecast_queue_limit=128,
                        continuous_batching=continuous, launch_environment={k: env.get(k) for k in launch_keys},
                        prefill_group_steps=env.get(PREFILL_GROUP_STEPS_ENV, '0') if continuous else None,
                        vllm='0.33.0', vllm_runner='V1', batch_wait_ms=0, diagnostic_trace=args.diagnostic)
    elif engine == 'fastapi':
        command = [sys.executable, '-m', 'uvicorn', 'benchmarks.engines.run:fastapi_app', '--factory', '--host', '127.0.0.1',
                   '--port', str(port), '--workers', '1', '--no-access-log', '--log-level', 'warning']
        settings.update(transport='forecast JSON /pooling', batching='independent requests, native call lock')
    elif engine in RAY_ENGINES:
        if not args.ray_overlay:
            raise ValueError('Ray engine requires --ray-overlay')
        env['PYTHONPATH'] += os.pathsep + str(args.ray_overlay)
        # Leave room for the Ray session suffix in the Unix socket path.
        ray_runtime = Path(tempfile.mkdtemp(prefix='v51r-', dir='/tmp')) / 'runtime'
        command = [sys.executable, '-m', 'benchmarks.engines.ray_forecast', '--adapter', args.adapter,
                   '--port', str(port), '--ray-temp-dir', str(ray_runtime), '--batch-wait-ms', str(args.ray_batch_wait_ms)]
        settings.update(max_active_slots=4, batch_wait_ms=args.ray_batch_wait_ms, ray='2.60.0', batching='Ray Serve @serve.batch',
                        ray_run_dir=str(ray_runtime))
        if engine == RAY_WIDE_ENGINE:
            ceiling = spec.eager_fp32_admission_ceiling
            command += ['--max-requests', str(ceiling.max_scheduled_requests),
                        '--row-cap', str(ceiling.max_execution_rows), '--group-policy', 'shape']
            settings.update(max_active_slots=ceiling.max_scheduled_requests, max_model_rows=ceiling.max_execution_rows,
                            batching='Ray Serve @serve.batch, equal shapes grouped anywhere in a batch')
    else:
        model_repo = directory / 'model-repository'
        export_directory = args.export_directory if engine == COMPILED_ENGINE else None
        batching = {}
        if engine == TRITON_WIDE_ENGINE:
            ceiling = spec.eager_fp32_admission_ceiling
            batching = dict(max_requests=ceiling.max_scheduled_requests, row_cap=ceiling.max_execution_rows,
                            queue_delay_us=round(args.triton_batch_wait_ms * 1000), group_by_shape=True)
            env['VTSFM_ISSUE51_TRITON_TRACE'] = str((directory / 'calls.jsonl').resolve())
        triton.build_model_repository(model_repo, adapter=args.adapter, python_backend_stub=args.triton_stub,
                                      export_directory=export_directory, **batching)
        import_info = subprocess.check_output([str(args.triton_python), '-c',
            'import sys,sysconfig,json; print(json.dumps([sys.base_prefix,sys.prefix,sysconfig.get_path("purelib")]))'],
            text=True)
        base, prefix, packages = map(Path, json.loads(import_info))
        env['PYTHONPATH'] += os.pathsep + os.pathsep.join(map(str, (*args.triton_overlay, packages)))
        command, triton_env = triton.launch_command(args.triton_binary, model_repo, port, environment=env,
                                            python_prefix=prefix)
        env.update(triton_env)
        installation = args.triton_binary.resolve().parent.parent
        command += [f'--backend-directory={installation / "backends"}', '--exit-timeout-secs=10']
        limited_libraries = [installation / 'lib', base / 'lib', installation / 'runtime-lib']
        env['PYTHONHOME'] = str(base)
        env['LD_LIBRARY_PATH'] = os.pathsep.join([*map(str, limited_libraries), env.get('LD_LIBRARY_PATH', '')]).rstrip(os.pathsep)
        settings.update(max_active_slots=4, batch_wait_ms=2, batching='Triton dynamic batcher',
                        transport='Triton V2 HTTP JSON BYTES', triton_binary=str(args.triton_binary),
                        triton_python=str(args.triton_python))
        if batching:
            settings.update(max_active_slots=batching['max_requests'], max_model_rows=batching['row_cap'],
                            batch_wait_ms=args.triton_batch_wait_ms,
                            batching='Triton dynamic batcher, equal shapes grouped anywhere in a batch')
        if export_directory:
            from benchmarks.engines.exports import MANIFEST_FILE

            settings.update(execution='torchscript', max_model_rows=1,
                            export_manifest_sha256=_sha((export_directory / MANIFEST_FILE).read_bytes()))
    session = None
    if args.nsys:
        session = 'vtsfm51-' + uuid4().hex
        command = [str(args.nsys), 'launch', f'--session-new={session}', '--trace=cuda,nvtx,osrt',
                   '--trace-fork-before-exec=true', '--wait=all', *command]
        settings['diagnostic_trace'] = True
    record = dict(round=number, engine=engine, directory=directory.name, status='failed', settings=settings,
                  command=command, points=[])
    guarded = None
    try:
        with EngineProcesses(directory, ray_runtime) as owner, requests.Session() as control:
            control.trust_env = False
            started = time.perf_counter()
            child = owner.spawn(command, env, 'server')
            guarded = ServingMonitor(monitor, child)
            if engine.startswith('triton'):
                triton.ready(child, url, control, args.startup_timeout, guarded.verify, adapter=args.adapter)
            else:
                wait_ready(child, url, _StartupSession(control, guarded), args.startup_timeout)
            guarded.verify()
            record['ready_s'] = time.perf_counter() - started
            record['loaded_resident_gpu_bytes'] = guarded.used()

            def stats(reset):
                if engine in (*VTSFM_ENGINES, *RAY_ENGINES):
                    counters = memory(control, url, 'vllm', 'reset' if reset else 'stats')
                    if toto_forecast_graph is not None:
                        from benchmarks.toto_graph_http import _route

                        counters['graph'] = _route(control, url)
                    if timesfm_mode is not None:
                        from benchmarks.timesfm_chiller_graph_http import _route as timesfm_route

                        counters['graph'] = timesfm_route(control, url)
                    if moirai_graph is not None:
                        from benchmarks.timesfm_graph_http import _rpc

                        counters['graph'] = _rpc(control, url, 'bench_moirai_forecast')
                    if engine in RAY_ENGINES:
                        # Model-call counters before and after each point give its requests and rows per call.
                        response = control.get(url + '/metadata', timeout=20)
                        response.raise_for_status()
                        counters['diagnostics'] = response.json()['diagnostics']
                    return counters
                if engine == 'fastapi':
                    response = control.get(url + '/issue51/memory', params={'reset': str(reset).lower()}, timeout=15)
                    response.raise_for_status()
                    return response.json()
                return None

            if engine in VTSFM_ENGINES:
                record['metadata'] = memory(control, url, 'vllm', 'config')
                ensure_worker_gpu(record['metadata'], monitor.uuid, require_uuid=True)
                if record['metadata']['cuda_matmul_allow_tf32'] != (args.precision == 'tf32'):
                    raise ValueError(f'vTSFM CUDA matmul TF32 setting does not match {args.precision}')
            elif engine in ('fastapi', *RAY_ENGINES):
                response = control.get(url + '/metadata', timeout=20)
                response.raise_for_status()
                record['metadata'] = response.json()
                actual = record['metadata'].get('native', record['metadata'])
                runtime = actual['runtime']
                ensure_worker_gpu({'gpu': {'uuid': runtime['uuid']}}, monitor.uuid, require_uuid=True)
                if runtime['fast_unit_scaling'] != ('stride-aware' if args.baseline_fast_scaling else '0'):
                    raise ValueError('Baseline unit scaling did not match the requested setting')
                if runtime['torch_allow_tf32'] or actual['model_revision'] != get_adapter(args.adapter).model_revision:
                    raise ValueError('Alternate engine precision or checkpoint did not match')
            else:
                record['metadata'] = triton.metadata(control, url, adapter=args.adapter)
                lines = (directory / 'server.log').read_text().splitlines()
                prefix = 'ISSUE51_TRITON_RUNTIME '
                actual = json.loads(next(line.split(prefix, 1)[1] for line in lines if prefix in line))
                record['metadata']['native'] = actual
                runtime = actual['runtime']
                ensure_worker_gpu({'gpu': {'uuid': runtime['uuid']}}, monitor.uuid, require_uuid=True)
                if runtime['fast_unit_scaling'] != ('stride-aware' if args.baseline_fast_scaling else '0'):
                    raise ValueError('Baseline unit scaling did not match the requested setting')
                if runtime['torch_allow_tf32'] or actual['model_revision'] != get_adapter(args.adapter).model_revision:
                    raise ValueError('Triton backend precision or checkpoint did not match')
            parity = {}
            for name, case in cases.items():
                if name not in reference:
                    continue
                try:
                    identity = f'i51-parity-{len(parity)}'
                    if engine.startswith('triton'):
                        code, body = triton.send(control, url, identity, case, args.timeout, adapter=args.adapter)
                    else:
                        encoded = _forecast_body(model, case, settings.get('payload_form', 'json'))
                        response = control.post(url + '/pooling', data=encoded, timeout=args.timeout,
                            headers={'Content-Type': 'application/json', 'X-Request-Id': identity})
                        code, body = response.status_code, response.json()
                    if code != 200:
                        raise ValueError(f'HTTP {code}: {str(body)[:400]}')
                    parity[name] = {'status': 'passed', **compare_response(body, case, reference[name])}
                    record.setdefault('first_success_s', time.perf_counter() - started)
                except Exception as error:
                    parity[name] = dict(status='failed', error=repr(error))
            _write(directory / 'untimed-parity.json', parity)
            if session:
                profile = directory / 'server-profile'
                subprocess.run([str(args.nsys), 'start', f'--session={session}', '-o', str(profile),
                                '--force-overwrite=false', '--sample=none', '--cpuctxsw=none'],
                               check=True, timeout=60, stdout=subprocess.DEVNULL)
            try:
                for point in configurations(workloads, rates=args.rates):
                    if all(parity.get(name, {}).get('status') == 'passed' for name in point['names']):
                        record['points'].append(measure(directory / point_directory(point), point, cases, model,
                            args, number, guarded, stats, url=url, control=control, engine=engine,
                            stop=lambda: owner.stop(child), reference=reference))
            finally:
                if session:
                    subprocess.run([str(args.nsys), 'stop', f'--session={session}'],
                                   check=True, timeout=180, stdout=subprocess.DEVNULL)
                    trace_path = profile.with_suffix('.nsys-rep')
                    if not trace_path.is_file():
                        raise RuntimeError('Nsight did not write the warmed server trace')
                    record['nsys_trace'] = str(trace_path)
            if ray_runtime is not None:
                control.close()
                owner.stop(child)
                shutdown = ray_runtime / 'shutdown.json'
                if not shutdown.is_file() or not json.loads(shutdown.read_bytes()).get('closed_owned_cluster'):
                    raise RuntimeError('Ray did not record successful shutdown of the owned cluster')
            record['status'] = 'passed' if all(p['status'] == 'passed' for p in parity.values()) and all(
                p['status'] == 'passed' for p in record['points']) and len(parity) == len(cases) else 'partial'
    except Exception as error:
        record.update(error=repr(error))
        if guarded is not None and guarded.conflicts:
            raise
    finally:
        if session:
            with suppress(subprocess.SubprocessError):
                subprocess.run([str(args.nsys), 'shutdown', f'--session={session}'],
                               check=False, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if ray_runtime is not None:
            for filename in ('launch.json', 'shutdown.json'):
                evidence = ray_runtime / filename
                if evidence.is_file():
                    shutil.copyfile(evidence, directory / f'ray-{filename}')
        record['ownership'] = dict(checks=guarded.checks if guarded else 0,
                                   foreign_processes=guarded.conflicts if guarded else [])
        _write(directory / 'server.json', record)
    monitor.wait_idle()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', choices=ADAPTERS, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engines', nargs='+', choices=(*ENGINES, COMPILED_ENGINE, MOIRAI_UNIVARIATE_ENGINE, WIDE_ENGINE,
                                                         RAY_WIDE_ENGINE, TRITON_WIDE_ENGINE, FUSED_ENGINE))
    parser.add_argument('--precision', choices=('fp32', 'tf32'), default='fp32',
                        help='Precision for vTSFM and the native reference; other engines support only fp32')
    parser.add_argument('--moirai-request-split', action='store_true',
                        help='Experimental (#151): vTSFM Moirai runs linear layers once per request in shared calls')
    parser.add_argument('--toto-request-split', action='store_true',
                        help='Experimental (#145): vTSFM Toto runs linear layers once per request in shared calls')
    parser.add_argument('--moirai-forecast-graph', choices=('dynamic',),
                        help='Experimental: serve Moirai vTSFM engines with dynamic CUDA graphs for repeated call shapes')
    parser.add_argument('--timesfm-forecast-mode', choices=('dense-dynamic',),
                        help='Experimental: serve TimesFM vTSFM engines with dynamic CUDA graphs for repeated call layouts')
    parser.add_argument('--toto-forecast-graph', nargs='+', metavar='SHAPE',
                        help='vTSFM Toto CUDA graphs: ROWS CONTEXT HORIZON, fused, or dynamic (experimental)')
    parser.add_argument('--fuse-horizons', action='store_true',
                        help='Start vTSFM with VTSFM_FUSE_HORIZONS=1 (TimesFM and Toto whole forecasts)')
    parser.add_argument('--fuse-contexts', action='store_true',
                        help='Start vTSFM with VTSFM_FUSE_CONTEXTS=1 (Toto whole forecasts)')
    parser.add_argument('--baseline-fast-scaling', action='store_true',
                        help="Run the FastAPI, Ray and Triton Toto model with vTSFM's inference scaling shim (#74)")
    parser.add_argument('--toto-unit-scaling', choices=('0', '1', 'native-layout', 'stride-aware'),
                        help='Set VTSFM_TOTO_FAST_UNIT_SCALING for vTSFM (default: the server default, stride-aware)')
    parser.add_argument('--trace-calls', action='store_true',
                        help='Log each vTSFM model call to calls.jsonl, as triton-wide always does')
    parser.add_argument('--counterbalance', action='store_true',
                        help='Reverse the engine order in even rounds instead of only rotating it')
    parser.add_argument('--payload-form', choices=('json', 'base64'), default='json',
                        help='Use compact FP32 input for eligible FastAPI and vTSFM requests')
    parser.add_argument('--ray-overlay', type=Path)
    parser.add_argument('--triton-batch-wait-ms', type=float, default=2,
                        help='Triton queue delay for triton-wide (default: 2)')
    parser.add_argument('--ray-batch-wait-ms', type=float, default=2.,
                        help='How long Ray Serve holds a batch open after its first request, even while the GPU is busy')
    parser.add_argument('--triton-binary', type=Path)
    parser.add_argument('--triton-python', type=Path)
    parser.add_argument('--triton-overlay', type=Path, action='append', default=[])
    parser.add_argument('--triton-stub', type=Path, help='Optional per-model Python backend stub matching --triton-python')
    parser.add_argument('--export-directory', type=Path, help='Parity-gated B1/C2048/H96 TorchScript artifact')
    parser.add_argument('--workloads', nargs='+', choices=('w1', 'w2', 'w3', 'w4', 'w5', 'w6'))
    parser.add_argument('--rates', nargs='+', type=float, default=RATES)
    parser.add_argument('--diagnostic', action='store_true', help='Write model traces only in a separate smoke run')
    parser.add_argument('--nsys', type=Path, help='Profile the HTTP engine in a separate diagnostic run')
    parser.add_argument('--reference-dir', type=Path, help='Reuse clean independent direct reference and samples')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--requests', type=int, default=100)
    parser.add_argument('--seed', type=int, default=53_751)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--startup-timeout', type=float, default=180)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--native-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.engines is None:
        args.engines = [engine for engine in ENGINES
                        if engine != 'vtsfm-continuous' or args.adapter == 'timesfm25']
    if 'vtsfm-continuous' in args.engines and args.adapter != 'timesfm25':
        parser.error('This comparison uses forecast-block scheduling only for TimesFM')
    if MOIRAI_UNIVARIATE_ENGINE in args.engines and args.adapter != 'moirai2':
        parser.error(f'{MOIRAI_UNIVARIATE_ENGINE} requires --adapter moirai2')
    if not args.native_worker and args.precision != 'fp32' and any(engine not in VTSFM_ENGINES for engine in args.engines):
        parser.error('Only vTSFM engines support --precision tf32')
    wide_engines = [engine for engine in args.engines if engine in (WIDE_ENGINE, FUSED_ENGINE)]
    if wide_engines and args.precision != 'fp32':
        parser.error(f'{wide_engines[0]} requires --precision fp32; no other precision qualifies for the wider ceiling')
    if args.payload_form == 'base64' and any(engine not in BASE64_ENGINES for engine in args.engines):
        parser.error('base64 payloads require FastAPI or vTSFM')
    if not args.native_worker and any(engine.startswith('triton') for engine in args.engines):
        if args.triton_binary is None or args.triton_python is None:
            parser.error('Triton requires --triton-binary and --triton-python')
    if COMPILED_ENGINE in args.engines and (
        args.export_directory is None or not {'w1', 'w3'}.intersection(args.workloads or ('w1', 'w3'))
    ):
        parser.error('Compiled Triton requires --export-directory and at least one of W1 and W3')
    if not args.native_worker and set(RAY_ENGINES) & set(args.engines) and args.ray_overlay is None:
        parser.error('Ray requires --ray-overlay')
    if args.adapter != 'toto2' and (args.baseline_fast_scaling or args.toto_unit_scaling is not None):
        parser.error('Unit scaling options require Toto')
    if args.ray_batch_wait_ms < 0 or args.triton_batch_wait_ms < 0:
        parser.error('Use a nonnegative batch wait')
    if args.rounds < 1 or args.requests < 1 or len(set(args.engines)) != len(args.engines):
        parser.error('Use positive repeat/request counts and unique engines')
    if args.nsys and not args.diagnostic:
        parser.error('--nsys requires --diagnostic')
    raw_cases = args.cases.read_bytes()
    case_doc = json.loads(raw_cases)
    all_cases = {case['name']: case for case in case_doc['cases']}
    if case_doc['adapter'] != args.adapter:
        parser.error('Workload manifest adapter does not match --adapter')
    declared = case_doc['workloads']
    selected = args.workloads or declared
    if set(selected) - declared.keys():
        parser.error('Requested workloads are missing from the case manifest')
    workloads = {name: declared[name] for name in selected}
    cases = {name: all_cases[name] for name in dict.fromkeys(name for names in workloads.values() for name in names)}
    if len(set(args.rates)) != len(args.rates) or any(not 0 < rate < float('inf') for rate in args.rates):
        parser.error('Use unique positive finite W3 rates')
    spec = get_adapter(args.adapter)
    if args.diagnostic and args.requests >= 100:
        parser.error('Diagnostic traces and primary benchmark timing must remain separate')
    args.output = args.output.resolve()
    monitor = GpuMonitor(args.gpu)
    if args.native_worker:
        try:
            native_pass(args, args.output, workloads, cases, spec.model_id, monitor)
        finally:
            monitor.close()
        return
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise RuntimeError('Benchmark requires a clean pinned checkout')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'cases.json').write_bytes(raw_cases)
    packages = {}
    for package in ('torch', 'vllm', 'transformers', 'numpy', 'fastapi', 'uvicorn',
                    {'timesfm25': 'timesfm', 'toto2': 'toto-2', 'moirai2': 'uni2ts'}[args.adapter]):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    manifest = dict(status='running', commit=sha, adapter=args.adapter, gpu=monitor.metadata(),
        packages=packages, model_id=spec.model_id, model_revision=spec.model_revision,
        case_manifest_sha256=_sha(raw_cases), native_reference_sha256=None,
        configuration=dict(engines=(['native'] if args.reference_dir is None else []) + args.engines,
            rounds=args.rounds, requests=args.requests, payload_form=args.payload_form, precision=args.precision,
            fuse_horizons=args.fuse_horizons, fuse_contexts=args.fuse_contexts, trace_calls=args.trace_calls,
            baseline_fast_scaling=args.baseline_fast_scaling, toto_unit_scaling=args.toto_unit_scaling,
            counterbalance=args.counterbalance, ray_batch_wait_ms=args.ray_batch_wait_ms,
            triton_batch_wait_ms=args.triton_batch_wait_ms,
            seed=args.seed, diagnostic=args.diagnostic, native_fifo_w3=True,
            expected_points=list(configurations(workloads, rates=args.rates)),
            native_expected_points=list(configurations(workloads, native=True, rates=args.rates))), servers=[])
    save = lambda: _write(args.output / 'manifest.json', manifest)
    save()
    try:
        if args.reference_dir is None:
            directory = args.output / 'native-process'
            directory.mkdir()
            monitor.assert_idle()
            with OwnedProcesses(directory) as owner:
                command = [sys.executable, '-m', 'benchmarks.engines.run', '--adapter', args.adapter, '--cases', str(args.cases),
                           '--output', str(args.output), '--rounds', str(args.rounds), '--requests', str(args.requests),
                           '--gpu', str(args.gpu), '--seed', str(args.seed), '--precision', args.precision, '--native-worker']
                if args.workloads:
                    command.extend(['--workloads', *args.workloads])
                command.extend(['--rates', *map(str, args.rates)])
                child = owner.spawn(command, environment(args), 'native')
                guard = ServingMonitor(monitor, child)
                while child.poll() is None:
                    guard.verify()
                    time.sleep(.25)
                if child.returncode:
                    raise RuntimeError(f'Native reference process exited {child.returncode}')
            cleanup = (directory / 'cleanup.json').read_bytes()
            monitor.wait_idle()
            for number in range(1, args.rounds + 1):
                native_dir = args.output / f'round-{number}-native'
                (native_dir / 'cleanup.json').write_bytes(cleanup)
                manifest['servers'].append(json.loads((native_dir / 'server.json').read_bytes()))
        else:
            prior = json.loads((args.reference_dir / 'manifest.json').read_bytes())
            if (prior['commit'] != sha or prior['case_manifest_sha256'] != _sha(raw_cases)
                    or prior['configuration'].get('precision', 'fp32') != args.precision):
                raise ValueError('Cannot reuse mismatched native reference')
            reference_path = args.reference_dir / 'native-reference.json'
            (args.output / 'native-reference.json').write_bytes(reference_path.read_bytes())
        reference_raw = (args.output / 'native-reference.json').read_bytes()
        manifest['native_reference_sha256'] = _sha(reference_raw)
        reference = json.loads(reference_raw)['forecasts']
        save()
        for number in range(1, args.rounds + 1):
            for engine in engine_order(args.engines, number, args.counterbalance):
                directory = args.output / f'round-{number}-{engine}'
                print(f'Starting {args.adapter} {engine} round {number}', flush=True)
                try:
                    graph = args.toto_forecast_graph
                    if graph is not None:
                        graph = graph[0] if graph in (['fused'], ['dynamic']) else tuple(map(int, graph))
                    server = run_http(args, engine, directory, monitor, cases, workloads,
                                      spec.model_id, reference, number, toto_forecast_graph=graph)
                except Exception as error:
                    monitor.assert_idle()
                    server = dict(engine=engine, round=number, directory=directory.name, status='failed',
                                  settings={}, points=[], error=repr(error),
                                  ownership={'checks': 0, 'foreign_processes': []})
                    print(str(error), flush=True)
                manifest['servers'].append(server)
                save()
        manifest['status'] = 'passed' if all(server['status'] == 'passed' for server in manifest['servers']) else 'partial'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        try:
            monitor.assert_idle()
            manifest['gpu_idle_after_cleanup'] = True
        except RuntimeError:
            manifest['gpu_idle_after_cleanup'] = False
        monitor.close()
        save()
    return 0 if manifest['status'] == 'passed' and manifest['gpu_idle_after_cleanup'] else 2


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    sys.exit(main())
