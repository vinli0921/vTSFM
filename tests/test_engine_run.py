"""CPU checks for evidence written by the cross-engine benchmark runner."""

import json
from types import SimpleNamespace

import pytest

from benchmarks.engines import run


def test_compact_trace_keeps_the_logical_cases_and_item_ids():
    case = {'name': 'case', 'data': {
        'inputs': [{'item_id': 'original', 'target': [1.25, -0.5]}],
        'parameters': {'prediction_length': 4, 'quantile_levels': [0.5]},
    }}
    point = {'load': 'poisson', 'case_group': 'W3', 'names': ['case'], 'rate': 80}
    dense, dense_cases = run.trace(point, {'case': case}, 'model', 2, 1, 0)
    compact, compact_cases = run.trace(point, {'case': case}, 'model', 2, 1, 0,
                                       payload_form='base64')
    for fields in ('case', 'item_ids', 'offset_s'):
        assert [entry[fields] for entry in compact] == [entry[fields] for entry in dense]
    assert dense_cases == compact_cases
    assert compact[0]['payload_sha256'] != dense[0]['payload_sha256']
    compact_data = json.loads(compact[0]['encoded'])['data']
    from vtsfm.adapters.forecast import parse_request
    from vtsfm.adapters.moirai2.spec import FORECAST_SETTINGS

    assert 'inputs' not in compact_data
    inputs, horizon, levels = parse_request(compact_data, FORECAST_SETTINGS)
    assert inputs[0]['item_id'] == compact[0]['item_ids'][0]
    assert list(inputs[0]['target']) == [1.25, -0.5]
    assert horizon == 4 and list(levels) == [0.5]


@pytest.mark.parametrize('adapter,engine,form,error', [
    ('timesfm25', 'vtsfm-moirai-univariate', 'json', 'requires --adapter moirai2'),
    ('moirai2', 'ray', 'base64', 'base64 payloads require FastAPI or vTSFM'),
])
def test_experimental_arms_refuse_incompatible_configuration(monkeypatch, capsys, adapter, engine, form, error):
    monkeypatch.setattr('sys.argv', ['run', '--adapter', adapter, '--engines', engine,
                                  '--payload-form', form, '--cases', 'unused', '--output', 'unused'])
    with pytest.raises(SystemExit, match='2'):
        run.main()
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("engine", ["native", "vtsfm-whole"])
def test_sequential_interrupt_keeps_finished_samples(tmp_path, monkeypatch, engine):
    calls = 0

    def forecast(*args, **kwargs):
        nonlocal calls
        calls += 1
        # Three warmups, two completed timed calls, and one interrupted call.
        if calls == 6:
            raise KeyboardInterrupt
        identity = kwargs.get("headers", {}).get("X-Request-Id")
        body = {"request_id": f"pooling-{identity}", "data": {"predictions": [{}]}}
        return SimpleNamespace(status_code=200, json=lambda: body)

    monkeypatch.setattr(run, "native_comparison", lambda *args: None)
    monkeypatch.setattr(run, "compare_response", lambda *args: None)
    native = SimpleNamespace(predict_array=forecast) if engine == "native" else None
    monitor = SimpleNamespace(verify=lambda: None, used=lambda: 2048, conflicts=[])
    args = SimpleNamespace(requests=8, seed=0, nsys=None, timeout=1, payload_form='json')
    case = {"name": "case", "data": {"inputs": [{"item_id": "series", "target": [0.0]}]}}
    point = dict(load="sequential", names=["case"], case_group="W1", workload="W1", rate=None)
    directory = tmp_path / "W1"

    with pytest.raises(KeyboardInterrupt):
        run.measure(directory, point, {"case": case}, "model", args, 1, monitor, lambda _: {},
                    engine=engine, native=native, control=SimpleNamespace(post=forecast),
                    url="http://localhost", reference={"case": None})

    result = json.loads((directory / "point.json").read_text())
    assert result["status"] == "failed"
    assert result["interrupted"] is True
    assert result["offered"] == 3
    assert result["completed"] == 2
    assert result["rejected"] == result["failed"] == 0
    assert result["elapsed_wall_s"] > 0
    assert [sample["index"] for sample in result["samples"]] == [0, 1]
    assert all(sample["latency_s"] >= 0 for sample in result["samples"])
    assert result["peak_resident_gpu_bytes"] == 2048
    assert result["nvml_samples"]
