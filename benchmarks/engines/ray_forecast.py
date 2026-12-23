#!/usr/bin/env python3
"""Ray Serve comparator using the independent upstream forecasting APIs.

Use ray[serve]==2.60.0 in a separate adapter-matched environment. Forecast math
comes from tests/model_integration_support.NativeForecaster, not vTSFM runtime.
Imports and --help require neither Ray nor Torch/CUDA.
"""

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
RAY_PIN = '2.60.0'


class ForecastBatchCore:
    """Group compatible requests within the row limit and return each forecast in request order.

    Tests can use a CPU forecaster without starting Ray.
    """

    def __init__(self, adapter, forecaster, *, max_requests=4, row_cap=None, group_by_shape=False,
                 trace_file=None):
        from vtsfm.adapters import get_adapter
        from model_integration_support import forecast_settings

        self.adapter, self.native = adapter, forecaster
        self.spec, self.settings = get_adapter(adapter), forecast_settings(adapter)
        self.row_cap = row_cap or self.spec.admission_limits.max_execution_rows
        self.group_by_shape = group_by_shape
        self.max_requests, self.trace_file = max_requests, Path(trace_file) if trace_file else None
        self.call_widths = Counter()
        self.completed_requests = self.model_calls = 0

    def prepare(self, payload):
        from vtsfm.adapters.forecast import parse_request

        if not isinstance(payload, dict) or set(payload) != {'model', 'task', 'data'}:
            raise ValueError('Expected exactly model, task, and data')
        if payload['model'] != self.spec.model_id or payload['task'] != 'plugin':
            raise ValueError('Expected the selected model and task=plugin')
        inputs, horizon, levels = parse_request(payload['data'], self.settings)
        if len(inputs) > self.spec.admission_limits.max_request_rows:
            raise ValueError(f'Forecast request rows {len(inputs)} exceeds limit '
                             f'{self.spec.admission_limits.max_request_rows}')
        lengths = [len(item['target']) for item in inputs]
        return {'data': payload['data'], 'rows': len(inputs), 'horizon': horizon,
                'levels': levels, 'item_ids': [i.get('item_id') for i in inputs],
                'lengths': lengths, 'ragged': len(set(lengths)) != 1,
                'key': (max(lengths), horizon)}

    def groups(self, requests):
        """Group adjacent requests with the same context length and horizon.

        Keep each request with unequal history lengths in a separate group.
        With group_by_shape, equal shapes anywhere in the batch share a group,
        in order of first arrival, so interleaved mixed traffic still batches.
        """
        if self.group_by_shape:
            groups, open_groups = [], {}
            for index, request in enumerate(requests):
                if request['ragged']:
                    groups.append([index])
                    continue
                group = open_groups.get(request['key'])
                if group is None or group['rows'] + request['rows'] > self.row_cap:
                    group = open_groups[request['key']] = {'rows': 0, 'members': []}
                    groups.append(group['members'])
                group['members'].append(index)
                group['rows'] += request['rows']
            yield from groups
            return
        pending, rows, key = [], 0, None
        for index, request in enumerate(requests):
            if request['ragged']:
                if pending:
                    yield pending
                    pending, rows, key = [], 0, None
                yield [index]
                continue
            if pending and (request['key'] != key or rows + request['rows'] > self.row_cap):
                yield pending
                pending, rows, key = [], 0, None
            pending.append(index)
            rows += request['rows']
            key = request['key']
        if pending:
            yield pending

    def predict_batch(self, requests):
        from vtsfm.adapters.forecast import format_predictions

        if not requests or len(requests) > self.max_requests:
            raise ValueError('Ray batch contains zero requests or exceeds the configured request cap')
        responses = [None] * len(requests)
        for indices in self.groups(requests):
            members = [requests[index] for index in indices]
            total = sum(member['rows'] for member in members)
            if total > self.row_cap:
                raise AssertionError('Internal batch planner exceeded row cap')
            data = {'inputs': [item for member in members for item in member['data']['inputs']],
                    'parameters': {'prediction_length': members[0]['horizon'],
                                   'quantile_levels': list(self.settings.quantiles)}}
            values = self.native.predict_array(data)
            expected = (total, len(self.settings.quantiles), members[0]['horizon'])
            if tuple(values.shape) != expected:
                raise ValueError(f'Official model returned {values.shape}; expected {expected}')
            self.model_calls += 1
            self.call_widths[(len(indices), total)] += 1
            if self.trace_file:
                with self.trace_file.open('a') as output:
                    output.write(json.dumps({'call': self.model_calls, 'nrequests': len(indices),
                        'nrows': total, 'request_rows': [m['rows'] for m in members],
                        'contexts': [max(m['lengths']) for m in members],
                        'horizon': members[0]['horizon'], 'ragged': [m['ragged'] for m in members]}) + '\n')
            cursor = 0
            for index, member in zip(indices, members, strict=True):
                stop = cursor + member['rows']
                responses[index] = format_predictions(values[cursor:stop], member['item_ids'],
                    member['levels'], member['horizon'], self.settings)
                cursor = stop
        self.completed_requests += len(requests)
        return responses

    def diagnostics(self):
        return {'completed_requests': self.completed_requests, 'model_calls': self.model_calls,
                'actual_call_width_counts': [{'nrequests': n, 'nrows': rows, 'count': count}
                    for (n, rows), count in sorted(self.call_widths.items())],
                'trace_enabled': self.trace_file is not None}

    def memory(self, method):
        import torch

        device = self.native.device
        torch.cuda.synchronize(device)
        if method == 'bench_memory_reset':
            torch.cuda.reset_peak_memory_stats(device)
        if method == 'bench_memory_config':
            properties = torch.cuda.get_device_properties(device)
            return {'torch_version': str(torch.__version__),
                    'float32_matmul_precision': torch.get_float32_matmul_precision(),
                    'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                    'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                    'num_threads': torch.get_num_threads(),
                    'gpu': {'name': properties.name, 'device': str(device),
                            'uuid': str(getattr(properties, 'uuid', ''))}}
        return {'device': str(device), 'allocated_bytes': torch.cuda.memory_allocated(device),
                'reserved_bytes': torch.cuda.memory_reserved(device),
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}


def deployment(serve, args, provenance):
    from fastapi import FastAPI, HTTPException, Request
    from starlette.responses import JSONResponse

    app = FastAPI()

    @serve.deployment(num_replicas=1, ray_actor_options={'num_gpus': 1, 'num_cpus': 1},
                      max_ongoing_requests=args.max_ongoing)
    @serve.ingress(app)
    class RayForecast:
        def __init__(self):
            from model_integration_support import NativeForecaster

            self.native = NativeForecaster(args.adapter)
            self.core = ForecastBatchCore(args.adapter, self.native,
                                           max_requests=args.max_requests, row_cap=args.row_cap,
                                           group_by_shape=args.group_policy == 'shape',
                                           trace_file=args.trace_file)
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='official-forecast')
            self.pending = 0
            self.batched.set_max_batch_size(args.max_requests)
            self.batched.set_batch_wait_timeout_s(args.batch_wait_ms / 1000)

        @serve.batch(max_batch_size=4, batch_wait_timeout_s=.002, max_concurrent_batches=1)
        async def batched(self, requests):
            # Run GPU calls on one thread so the event loop can fill the next batch.
            # TimesFM calls compile() before each forecast. Keep both operations
            # on that thread. NativeForecaster sets torch.inference_mode there.
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self.executor, self.core.predict_batch, requests)

        @app.get('/ready')
        @app.get('/health')
        async def ready(self):
            return {'status': 'ok', 'adapter': args.adapter}

        @app.get('/metadata')
        async def metadata(self):
            # Read counters on the forecast thread to prevent updates during iteration.
            diagnostics = await asyncio.get_running_loop().run_in_executor(
                self.executor, self.core.diagnostics)
            return {**self.native.metadata(), **provenance,
                    'engine': 'ray-serve', 'ray': RAY_PIN, 'model_replicas': 1,
                    'max_batch_requests': args.max_requests, 'max_batch_rows': self.core.row_cap,
                    'batch_wait_timeout_s': args.batch_wait_ms / 1000,
                    'max_concurrent_batches': 1, 'max_ongoing_requests': args.max_ongoing,
                    'batch_policy': ('equal dense context/horizon anywhere in the batch'
                                     if args.group_policy == 'shape' else 'FIFO equal dense context/horizon')
                    + '; isolated ragged; row-budget splitting',
                    'pending_http_requests': self.pending, 'diagnostics': diagnostics}

        @app.post('/pooling')
        async def pooling(self, payload: dict, request: Request):
            try:
                prepared = self.core.prepare(payload)
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
            identity = request.headers.get('X-Request-Id') or str(uuid4())
            self.pending += 1
            try:
                data = await self.batched(prepared)
            except ValueError as error:
                raise HTTPException(500, str(error)) from error
            finally:
                self.pending -= 1
            return JSONResponse({'request_id': f'pooling-{identity}', 'created_at': int(time.time()), 'data': data})

        async def memory_call(self, method):
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self.executor, self.core.memory, method)

        @app.get('/memory/config')
        async def memory_config(self):
            return await self.memory_call('bench_memory_config')

        @app.get('/memory/stats')
        async def memory_stats(self):
            return await self.memory_call('bench_memory_stats')

        @app.post('/memory/reset')
        async def memory_reset(self):
            if self.pending:
                raise HTTPException(409, 'Drain HTTP requests before resetting peaks')
            return await self.memory_call('bench_memory_reset')

        @app.post('/collective_rpc')
        async def collective_rpc(self, payload: dict):
            method = payload.get('method')
            if payload.get('args', []) or method not in (
                    'bench_memory_config', 'bench_memory_stats', 'bench_memory_reset', 'bench_request_state'):
                raise HTTPException(400, 'Unsupported comparator diagnostic method/arguments')
            if method == 'bench_request_state':
                result = {'pending_http_requests': self.pending, 'worker_requests': self.pending,
                          'worker_slots': 0 if not self.pending else None}
            else:
                if method == 'bench_memory_reset' and self.pending:
                    raise HTTPException(409, 'Drain HTTP requests before resetting peaks')
                result = await self.memory_call(method)
            return {'results': [result]}

    return RayForecast.bind()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', choices=('timesfm25', 'toto2', 'moirai2'), required=True)
    parser.add_argument('--port', type=int, default=18051)
    parser.add_argument('--runtime-dir', '--ray-temp-dir', dest='runtime_dir', type=Path,
                        help='Fresh directory for this owned Ray cluster')
    parser.add_argument('--max-requests', type=int, default=4)
    parser.add_argument('--batch-wait-ms', type=float, default=2.)
    parser.add_argument('--row-cap', type=int, help='Rows per model call (default: the adapter execution row limit)')
    parser.add_argument('--group-policy', choices=('adjacent', 'shape'), default='adjacent',
                        help='shape groups equal context/horizon requests anywhere in a batch, not only neighbours')
    parser.add_argument('--max-ongoing', type=int, default=128)
    parser.add_argument('--ray-cpus', type=int, default=4)
    parser.add_argument('--trace-file', type=Path, help='Optional diagnostic call log; leave off for primary timing')
    args = parser.parse_args()
    if args.runtime_dir is None:
        parser.error('--runtime-dir is required for an owned fresh cluster')
    if not 1 <= args.port <= 65535 or not 1 <= args.max_requests <= 16 or args.batch_wait_ms < 0:
        parser.error('Use a valid port, 1-16 batch requests, and nonnegative batch wait')
    if args.row_cap is not None and args.row_cap < 1:
        parser.error('Use a positive row cap')
    if args.max_ongoing < args.max_requests or args.ray_cpus < 2:
        parser.error('max-ongoing must cover a batch; reserve at least two Ray CPUs')
    for key, value in {'VTSFM_TEST_PRECISION': 'fp32', 'VTSFM_PRECISION': 'fp32',
                       'VTSFM_FORECAST_EXECUTION': 'eager', 'NVIDIA_TF32_OVERRIDE': '0',
                       'OMP_NUM_THREADS': '4'}.items():
        os.environ[key] = value
    # Use absolute paths because Ray replicas can have different working directories.
    # Preserve the order of the inherited paths, including the dependency overlay.
    inherited = [str(Path(path).resolve()) for path in os.environ.get('PYTHONPATH', '').split(os.pathsep) if path]
    os.environ['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(
        [*inherited, str(ROOT / 'tests'), str(ROOT / 'src'), str(ROOT)]))
    import ray
    from ray import serve

    if ray.__version__ != RAY_PIN:
        raise RuntimeError(f'Expected ray[serve]=={RAY_PIN}; found {ray.__version__}')
    args.runtime_dir = args.runtime_dir.resolve()
    args.runtime_dir.mkdir(parents=True, exist_ok=False)
    if args.trace_file:
        args.trace_file = args.trace_file.resolve()
        args.trace_file.parent.mkdir(parents=True, exist_ok=True)
        if args.trace_file.exists():
            raise FileExistsError(f'Refusing to overwrite trace {args.trace_file}')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', args.port))
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    # Use a private directory for this run. Keep the path short because Ray
    # adds session and socket names to the Unix socket path.
    session_root = Path(tempfile.mkdtemp(prefix='r51-', dir='/tmp'))
    provenance = {'source_revision': revision,
                  'owned_ray_session_root': str(session_root),
                  'comparator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'configuration': {key: str(value) if isinstance(value, Path) else value
                                    for key, value in vars(args).items()},
                  'packages': {name: importlib.metadata.version(name) for name in (
                      'ray', 'torch', 'transformers', 'numpy', 'fastapi', 'starlette',
                      'pydantic', 'pydantic-core', 'protobuf', 'grpcio', 'uvicorn')}}
    (args.runtime_dir / 'launch.json').write_text(json.dumps(provenance, indent=2) + '\n')
    done = threading.Event()

    def terminate(signum, frame):
        done.set()
        # Interrupt startup waits so cleanup can run if the parent cancels early.
        raise SystemExit(128 + signum)

    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, terminate)
    cluster_started = serve_started = False
    try:
        # Start a private cluster. Never attach to an existing service or run
        # the global `ray stop` command.
        ray.init(address='local', num_cpus=args.ray_cpus, num_gpus=1,
                 include_dashboard=False, namespace=f'issue51-{uuid4().hex}',
                 _node_ip_address='127.0.0.1', _temp_dir=str(session_root))
        cluster_started = True
        serve.start(http_options={'host': '127.0.0.1', 'port': args.port})
        serve_started = True
        serve.run(deployment(serve, args, provenance), name='issue51-forecast', route_prefix='/')
        # ray.init may install its own SIGTERM handler.
        signal.signal(signal.SIGTERM, terminate)
        print(json.dumps({'status': 'ready', 'url': f'http://127.0.0.1:{args.port}',
                          'runtime_dir': str(args.runtime_dir), 'adapter': args.adapter}), flush=True)
        stop_request = args.runtime_dir / 'stop'
        while not done.wait(.25) and not stop_request.exists():
            pass
    finally:
        try:
            if serve_started:
                serve.shutdown()
        finally:
            if cluster_started:
                ray.shutdown()
        log_directory = session_root / 'session_latest/logs'
        if log_directory.is_dir():
            shutil.copytree(log_directory, args.runtime_dir / 'ray-logs', symlinks=True)
        shutil.rmtree(session_root)
        (args.runtime_dir / 'shutdown.json').write_text(json.dumps({
            'closed_owned_cluster': True, 'removed_owned_ray_session_root': str(session_root)}) + '\n')


if __name__ == '__main__':
    main()
