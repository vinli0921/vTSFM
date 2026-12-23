import json
from types import SimpleNamespace

import numpy as np
import pytest


def test_moirai_triton_preserves_univariate_rows_and_ragged_histories():
    from benchmarks.engines import triton
    from model_integration_support import forecast_settings
    from vtsfm.adapters.forecast import format_predictions, parse_request
    from vtsfm.adapters.moirai2.admission import DEFAULT_LIMITS, forecast_cost

    calls = []

    def predict_array(data):
        histories = [row['target'] for row in data['inputs']]
        calls.append([len(history) for history in histories])
        horizon = data['parameters']['prediction_length']
        last = np.asarray([history[-1] for history in histories], dtype=np.float32)
        return np.broadcast_to(last[:, None, None], (len(histories), 9, horizon))

    model = triton.TritonPythonModel()
    model.np = np
    model.pb = SimpleNamespace(
        get_input_tensor_by_name=lambda request, name: request.tensor,
        InferenceResponse=SimpleNamespace,
        Tensor=lambda name, value: value,
        TritonError=lambda message, kind: (message, kind),
    )
    model.pb.TritonError.INVALID_ARG = 'invalid'
    model.pb.TritonError.INTERNAL = 'internal'
    model.settings = forecast_settings('moirai2')
    model.parse_request = parse_request
    model.format_predictions = format_predictions
    model.limits = DEFAULT_LIMITS
    model.forecast_cost = forecast_cost
    model.validate_geometry = None
    model.max_execution_rows = DEFAULT_LIMITS.max_execution_rows
    model.forecaster = SimpleNamespace(predict_array=predict_array)
    model.trace = None

    def request(identity, lengths):
        rows = [
            {'target': [index + 1] * length, 'item_id': f'{identity}-{index}'}
            for index, length in enumerate(lengths)
        ]
        payload = {'inputs': rows, 'parameters': {'prediction_length': 2, 'quantile_levels': [0.5]}}
        data = np.asarray([[triton._json(payload).encode()]], dtype=object)
        return SimpleNamespace(tensor=SimpleNamespace(as_numpy=lambda: data), request_id=lambda: identity)

    responses = model.execute([
        request('first', [3] * 3), request('second', [3] * 5),
        request('ragged', [3, 7]), request('separate', [3]),
    ])

    assert calls == [[3] * 8, [3, 7], [3]]
    for index, (identity, size) in enumerate((('first', 3), ('second', 5), ('ragged', 2), ('separate', 1))):
        encoded, = responses[index].output_tensors
        assert json.loads(encoded[0, 0]) == {'predictions': [
            {'item_id': f'{identity}-{row}', '0.5': [row + 1, row + 1]} for row in range(size)
        ]}

    calls.clear()
    responses = model.execute([
        request('almost', [3] * 7), request('overflow', [3] * 2),
        request('too-large', [3] * 9), request('after', [3] * 2),
    ])
    assert calls == [[3] * 7, [3] * 2, [3] * 2]
    assert responses[2].error[1] == 'invalid'


@pytest.mark.parametrize('adapter', ('timesfm25', 'toto2', 'moirai2'))
def test_triton_writes_bounded_batcher_and_v2_frame(tmp_path, adapter):
    from benchmarks.engines import triton

    root = triton.build_model_repository(tmp_path / 'models', adapter=adapter)
    config = (root / adapter / 'config.pbtxt').read_text()
    assert f'name: "{adapter}"' in config
    assert 'max_batch_size: 4' in config
    assert 'max_queue_delay_microseconds: 2000' in config
    assert 'max_queue_size: 128' in config
    assert (root / adapter / '1' / 'model.py').is_file()

    case = {'data': {'inputs': [{'target': [1, 2]}]}}
    wire_body = triton.wire_body('request-1', case, adapter=adapter)
    wire = json.loads(wire_body)
    tensor, = wire['inputs']
    assert wire['id'] == 'request-1'
    assert tensor['datatype'] == 'BYTES'
    assert tensor['shape'] == [1, 1]
    assert json.loads(tensor['data'][0]) == case['data']

    output = {'predictions': [{'0.5': [2]}]}

    def post(url, *, data, headers, timeout):
        assert url == f'http://localhost/v2/models/{adapter}/infer'
        assert data == wire_body
        return SimpleNamespace(status_code=200, json=lambda: {
            'id': wire['id'],
            'outputs': [{'name': 'PREDICTIONS', 'datatype': 'BYTES', 'shape': [1, 1],
                         'data': [json.dumps(output)]}],
        })

    status, body = triton.send(SimpleNamespace(post=post), 'http://localhost', wire['id'],
                               case, 1, adapter=adapter, prepared=wire_body)
    assert status == 200
    assert body == {'request_id': 'pooling-request-1', 'native_request_id': wire['id'], 'data': output}


@pytest.mark.parametrize('adapter', ('timesfm25', 'toto2'))
def test_triton_export_is_opt_in_and_uses_a_distinct_repository(tmp_path, adapter):
    from benchmarks.engines import triton

    artifact = tmp_path / 'artifact'
    root = triton.build_model_repository(tmp_path / 'compiled', adapter=adapter, export_directory=artifact)
    config = (root / adapter / 'config.pbtxt').read_text()
    assert f'key: "{triton.EXPORT_DIRECTORY}"' in config
    assert f'string_value: "{artifact}"' in config
    with pytest.raises(ValueError, match='No Triton export geometry'):
        triton.build_model_repository(tmp_path / 'unsupported', adapter='moirai2', export_directory=artifact)


def test_wide_engine_config_and_shape_groups(tmp_path):
    from benchmarks.engines import triton

    root = triton.build_model_repository(tmp_path / 'wide', adapter='toto2', max_requests=16, queue_delay_us=50000,
                                         row_cap=32, group_by_shape=True)
    config = (root / 'toto2' / 'config.pbtxt').read_text()
    assert 'max_batch_size: 16' in config and 'max_queue_delay_microseconds: 50000' in config
    assert 'key: "VTSFM_ROW_CAP" value { string_value: "32" }' in config
    assert 'key: "VTSFM_GROUP_POLICY" value { string_value: "shape" }' in config
    default = (triton.build_model_repository(tmp_path / 'default', adapter='toto2') / 'toto2' / 'config.pbtxt').read_text()
    assert 'max_batch_size: 4' in default and 'max_queue_delay_microseconds: 2000' in default
    assert 'VTSFM_ROW_CAP' not in default and 'VTSFM_GROUP_POLICY' not in default

    a, b = (512, 24), (512, 48)
    parsed = [{'index': i, 'key': key, 'rows': rows} for i, (key, rows) in
              enumerate([(a, 1), (b, 1), (a, 2), (None, 2), (b, 3), (a, 2)])]
    parsed.insert(3, None)
    assert [[r['index'] for r in g] for g in triton._shape_groups(parsed, 4)] == [[0, 2], [1, 4], [3], [5]]
    assert [[r['index'] for r in g] for g in triton._groups(parsed, 4)] == [[0], [1], [2], [3], [4], [5]]
