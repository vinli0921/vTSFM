"""Triton Python benchmark baseline using native forecasts and V2 HTTP."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time


ADAPTERS = ('timesfm25', 'toto2', 'moirai2')
INPUT_NAME = 'PAYLOAD'
OUTPUT_NAME = 'PREDICTIONS'
FRAME_SHAPE = (1, 1)
MAX_REQUESTS = 4
QUEUE_DELAY_US = 2000
EXPORT_DIRECTORY = 'VTSFM_EXPORT_DIRECTORY'
ROW_CAP = 'VTSFM_ROW_CAP'
GROUP_POLICY = 'VTSFM_GROUP_POLICY'


def _config(adapter, max_requests=MAX_REQUESTS, queue_delay_us=QUEUE_DELAY_US):
    if adapter not in ADAPTERS:
        raise ValueError(f'Unsupported Triton adapter {adapter!r}')
    return f'''name: "{adapter}"
backend: "python"
max_batch_size: {max_requests}
input [{{name: "{INPUT_NAME}" data_type: TYPE_STRING dims: [1]}}]
output [{{name: "{OUTPUT_NAME}" data_type: TYPE_STRING dims: [1]}}]
instance_group [{{count: 1 kind: KIND_GPU gpus: [0]}}]
dynamic_batching {{
  max_queue_delay_microseconds: {queue_delay_us}
  preserve_ordering: true
  default_queue_policy {{max_queue_size: 128}}
}}
'''


def _json(data):
    return json.dumps(data, separators=(',', ':'), allow_nan=False)


def _config_parameter(name, path):
    value = _json(str(Path(path).resolve()))
    return f'parameters {{ key: "{name}" value {{ string_value: {value} }} }}\n'


def build_model_repository(path, python_backend_stub=None, execution_env_path=None, *, adapter, export_directory=None,
                           max_requests=MAX_REQUESTS, queue_delay_us=QUEUE_DELAY_US, row_cap=None, group_by_shape=False):
    """Create a fresh model repository without importing any serving runtime."""
    root = Path(path).resolve()
    config = _config(adapter, max_requests, queue_delay_us)
    if row_cap is not None:
        config += f'parameters {{ key: "{ROW_CAP}" value {{ string_value: "{row_cap}" }} }}\n'
    if group_by_shape:
        config += f'parameters {{ key: "{GROUP_POLICY}" value {{ string_value: "shape" }} }}\n'
    if execution_env_path is not None:
        config += _config_parameter('EXECUTION_ENV_PATH', execution_env_path)
    if export_directory is not None:
        from benchmarks.engines.exports import ADAPTERS as export_adapters

        if adapter not in export_adapters:
            raise ValueError(f'No Triton export geometry for {adapter!r}')
        config += _config_parameter(EXPORT_DIRECTORY, export_directory)
    directory = root / adapter
    source = Path(__file__)
    version = directory / '1'
    if root.exists():
        raise FileExistsError(f'Refusing to replace existing model repository {root}')
    version.mkdir(parents=True)
    shutil.copyfile(source, version / 'model.py')
    (directory / 'config.pbtxt').write_text(config)
    if python_backend_stub is not None:
        shutil.copy2(python_backend_stub, directory / 'triton_python_backend_stub')
    return root


def launch_command(executable, model_repository, port, *, environment=None, metrics_port=None, python_prefix=None):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('Expected a valid HTTP port')
    args = [
        str(executable), f'--model-repository={Path(model_repository).resolve()}',
        '--http-address=127.0.0.1', f'--http-port={port}', '--allow-grpc=false',
        '--strict-readiness=true', '--exit-on-error=true',
        '--backend-config=python,stub-timeout-seconds=180',
        '--backend-config=python,shm-default-byte-size=8388608',
    ]
    if metrics_port is None:
        args.append('--allow-metrics=false')
    elif type(metrics_port) is int and 1 <= metrics_port <= 65535 and metrics_port != port:
        args += ['--metrics-address=127.0.0.1', f'--metrics-port={metrics_port}']
    else:
        raise ValueError('Metrics port must be valid and differ from the HTTP port')
    env = dict(os.environ if environment is None else environment)
    env.update(VIRTUAL_ENV=str(python_prefix or sys.prefix), PYTHONNOUSERSITE='1')
    return args, env


def ready(child, url, session, timeout, verify=None, *, adapter):
    """Wait for Triton and the model to become ready.

    If supplied, call verify before each poll to check process ownership.
    """
    import requests

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f'Triton exited before readiness with {child.returncode}')
        if verify is not None:
            verify()
        try:
            if (session.get(url + '/v2/health/ready', timeout=2).status_code == 200
                    and session.get(url + f'/v2/models/{adapter}/ready', timeout=2).status_code == 200):
                return
        except requests.RequestException:
            pass
        time.sleep(.25)
    raise TimeoutError(f'Triton did not become ready after {timeout:g} seconds')


def metadata(session, url, *, adapter):
    result = {}
    for label, path in (('server', '/v2'), ('model', f'/v2/models/{adapter}'),
                        ('config', f'/v2/models/{adapter}/config')):
        response = session.get(url + path, timeout=15)
        response.raise_for_status()
        result[label] = response.json()
    return result


def wire_body(identity, case, *, adapter):
    """Encode the request as a Triton V2 BYTES tensor before timing starts."""
    if adapter not in ADAPTERS:
        raise ValueError(f'Unsupported Triton adapter {adapter!r}')
    envelope = {
        'id': identity,
        'inputs': [{'name': INPUT_NAME, 'shape': list(FRAME_SHAPE), 'datatype': 'BYTES',
                    'data': [_json(case['data'])]}],
        'outputs': [{'name': OUTPUT_NAME, 'parameters': {'binary_data': False}}],
    }
    return _json(envelope).encode()


def send(session, url, identity, case, timeout, *, adapter, prepared=None):
    """Send a V2 request and verify the response ID and tensor format.

    Keep the Triton request ID alongside the ID that the pooling client expects.
    """
    response = session.post(url.rstrip('/') + f'/v2/models/{adapter}/infer',
                            data=wire_body(identity, case, adapter=adapter) if prepared is None else prepared,
                            headers={'Content-Type': 'application/json'}, timeout=timeout)
    try:
        body = response.json()
    except ValueError:
        if response.status_code == 200:
            raise ValueError('Triton success returned a non-JSON V2 envelope') from None
        return response.status_code, {'error': response.text}
    if response.status_code != 200:
        return response.status_code, body
    outputs = body.get('outputs', [])
    if (body.get('id') != identity or len(outputs) != 1
            or outputs[0].get('name') != OUTPUT_NAME or outputs[0].get('datatype') != 'BYTES'
            or outputs[0].get('shape') != list(FRAME_SHAPE)):
        raise ValueError('Unexpected Triton V2 response identity or tensor metadata')
    values = outputs[0].get('data')
    if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], str):
        raise ValueError('Expected exactly one JSON BYTES output in the Triton response')
    result = json.loads(values[0])
    if not isinstance(result, dict) or not isinstance(result.get('predictions'), list):
        raise ValueError('Triton forecasting result does not provide a prediction list')
    return 200, {'request_id': 'pooling-' + identity, 'native_request_id': body['id'], 'data': result}


def _shape_groups(parsed, max_rows):
    """Group equal shapes anywhere in the batch, in order of first arrival.

    This matches the shape policy of the tuned Ray Serve engine. Ragged requests stay separate.
    """
    groups, open_groups = [], {}
    for current in parsed:
        if current is None:
            continue
        key = current['key']
        if key is None:
            groups.append([current])
            continue
        group = open_groups.get(key)
        if group is None or sum(r['rows'] for r in group) + current['rows'] > max_rows:
            group = open_groups[key] = []
            groups.append(group)
        group.append(current)
    return groups


def _groups(parsed, max_rows):
    """Group adjacent requests with the same context length and horizon.

    Start a new group at the row limit. Keep ragged requests separate.
    """
    group, rows = [], 0
    for current in parsed:
        if current is None:
            if group:
                yield group
                group, rows = [], 0
            continue
        key = current['key']
        if group and (key is None or group[0]['key'] != key or rows + current['rows'] > max_rows):
            yield group
            group, rows = [], 0
        if key is None:
            yield [current]
        else:
            group.append(current)
            rows += current['rows']
    if group:
        yield group


class TritonPythonModel:
    """Serve one native model or one TorchScript export per Triton Python instance."""

    plan = staticmethod(_groups)

    def initialize(self, args):
        import numpy as np
        import triton_python_backend_utils as pb_utils

        from model_integration_support import NativeForecaster, forecast_settings
        from vtsfm.adapters import get_adapter
        from vtsfm.adapters.forecast import format_predictions, parse_request
        from vtsfm.admission import resolve_cost

        adapter = args['model_name']
        if adapter not in ADAPTERS:
            raise ValueError(f'Unsupported Triton adapter {adapter!r}')
        if args['model_instance_device_id'] != '0':
            raise ValueError('Expose one physical GPU as CUDA device 0 to this Triton benchmark')
        if os.environ.get('NVIDIA_TF32_OVERRIDE') != '0':
            raise ValueError('Triton benchmark requires NVIDIA_TF32_OVERRIDE=0')
        if os.environ.get('VTSFM_TEST_PRECISION', 'fp32') != 'fp32':
            raise ValueError('Triton benchmark requires FP32')
        spec = get_adapter(adapter)
        self.np = np
        self.pb = pb_utils
        self.settings = forecast_settings(adapter)
        self.parse_request = parse_request
        self.format_predictions = format_predictions
        self.limits = spec.admission_limits
        self.forecast_cost = resolve_cost(spec)
        self.validate_geometry = None
        self.max_execution_rows = self.limits.max_execution_rows
        parameters = json.loads(args['model_config']).get('parameters', {})
        export_directory = parameters.get(EXPORT_DIRECTORY, {}).get('string_value')
        if export_directory:
            from benchmarks.engines.exports import ExportedForecaster, validate_geometry

            self.forecaster = ExportedForecaster(adapter, export_directory)
            self.validate_geometry = validate_geometry
            self.max_execution_rows = 1
        else:
            self.forecaster = NativeForecaster(adapter)
            row_cap = parameters.get(ROW_CAP, {}).get('string_value')
            if row_cap:
                self.max_execution_rows = int(row_cap)
        self.plan = (_shape_groups if parameters.get(GROUP_POLICY, {}).get('string_value') == 'shape' else _groups)
        self.trace = os.environ.get('VTSFM_ISSUE51_TRITON_TRACE')
        print('ISSUE51_TRITON_RUNTIME ' + _json(self.forecaster.metadata()), flush=True)

    def _parse(self, request, index):
        tensor = self.pb.get_input_tensor_by_name(request, INPUT_NAME)
        if tensor is None:
            raise ValueError(f'Missing {INPUT_NAME}')
        array = tensor.as_numpy()
        if array.shape != FRAME_SHAPE or not isinstance(array[0, 0], (bytes, str)):
            raise ValueError('Expected one JSON BYTES value with shape [1,1] per request')
        data = json.loads(array[0, 0])
        inputs, horizon, levels = self.parse_request(data, self.settings)
        contexts = {len(item['target']) for item in inputs}
        rows = len(inputs)
        self.limits.validate_request(self.forecast_cost(rows, max(contexts), horizon))
        if self.validate_geometry is not None:
            self.validate_geometry(rows, contexts, horizon)
        return {'index': index, 'id': request.request_id(), 'rows': rows, 'data': data, 'horizon': horizon,
                'levels': levels, 'item_ids': [item.get('item_id') for item in inputs],
                'key': (next(iter(contexts)), horizon) if len(contexts) == 1 else None}

    def _execute(self, group):
        horizon = group[0]['horizon']
        # Combine only the batch dimension. Each series stays independent.
        # The native forecaster uses the true length of each history.
        inputs = [item for request in group for item in request['data']['inputs']]
        values = self.forecaster.predict_array({'inputs': inputs, 'parameters': {'prediction_length': horizon}})
        responses = []
        start = 0
        for request in group:
            stop = start + request['rows']
            data = self.format_predictions(
                values[start:stop], request['item_ids'], request['levels'], horizon, self.settings)
            array = self.np.asarray([[_json(data).encode()]], dtype=object)
            responses.append(self.pb.InferenceResponse(output_tensors=[self.pb.Tensor(OUTPUT_NAME, array)]))
            start = stop
        return responses

    def execute(self, requests):
        results, parsed = [None] * len(requests), []
        for index, request in enumerate(requests):
            try:
                parsed.append(self._parse(request, index))
            except (ValueError, UnicodeError) as error:
                results[index] = self.pb.InferenceResponse(
                    error=self.pb.TritonError(str(error), self.pb.TritonError.INVALID_ARG))
                parsed.append(None)
        groups = list(self.plan(parsed, self.max_execution_rows))
        for group in groups:
            try:
                for request, response in zip(group, self._execute(group), strict=True):
                    results[request['index']] = response
            except Exception as error:
                for request in group:
                    results[request['index']] = self.pb.InferenceResponse(
                        error=self.pb.TritonError(str(error), self.pb.TritonError.INTERNAL))
        if self.trace:
            event = {
                'scheduler_request_count': len(requests),
                'groups': [
                    {'request_ids': [r['id'] for r in group], 'rows': sum(r['rows'] for r in group),
                     'request_count': len(group), 'compatible_key': group[0]['key']} for group in groups
                ],
            }
            with open(self.trace, 'a') as stream:
                stream.write(_json(event) + '\n')
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', choices=ADAPTERS, required=True)
    parser.add_argument('--model-repository', required=True, type=Path)
    parser.add_argument('--python-backend-stub', type=Path, help='Optional matching custom stub executable')
    parser.add_argument('--execution-env-path', type=Path, help='Optional Triton-compatible Conda execution environment')
    parser.add_argument('--export-directory', type=Path, help='Optional qualified fixed-geometry TorchScript export')
    args = parser.parse_args()
    print(build_model_repository(args.model_repository, args.python_backend_stub, args.execution_env_path,
                                 adapter=args.adapter, export_directory=args.export_directory))


if __name__ == '__main__':
    main()
