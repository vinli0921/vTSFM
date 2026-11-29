"""CPU checks for evidence written by the cross-engine benchmark runner."""

import json
from types import SimpleNamespace

import pytest

from benchmarks.engines import run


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
    args = SimpleNamespace(requests=8, seed=0, nsys=None, timeout=1)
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
