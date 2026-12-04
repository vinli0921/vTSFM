"""CPU-only coverage of report qualification and comparator eligibility."""

import hashlib
import json

from benchmarks.engines.report import QUANTILES, markdown, summarize


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _run(root, *, change_plan=False, change_tolerance=False, adapter="moirai2"):
    root.mkdir()
    revision = "2e13348" + "b" * 33
    gpu = {"name": "NVIDIA A100", "uuid": "GPU-test", "driver": "595.91.07"}
    model = {"model_id": "test", "model_revision": "checkpoint"}
    native = {**model, "runtime": {
        "precision": "fp32", "float32_matmul_precision": "highest", "torch_allow_tf32": False,
        "nvidia_tf32_override": "0", "uuid": gpu["uuid"],
    }}
    cases = [{"name": "case", "data": {"inputs": [{"target": [0] * 2048}], "parameters": {"prediction_length": 96}}}]
    reference = {"metadata": native, "forecasts": {"case": []}, "errors": {}}
    manifest = {
        **model, "commit": revision, "gpu": gpu, "adapter": adapter, "status": "passed",
        "case_manifest_sha256": _save(root / "cases.json", {"cases": cases}),
        "native_reference_sha256": _save(root / "native-reference.json", reference),
        "packages": {"torch": "2.14.0+cu130", "vllm": "0.33.0"}, "configuration": {}, "servers": [],
    }
    entry = {"workload": "W1", "case_group": "W1", "load": "sequential", "names": ["case"], "directory": "W1"}
    engines = ("vtsfm-whole", "fastapi", "ray")
    quantile_check = {"series": 1, "prediction_length": 96, "quantile_levels": QUANTILES, "compared_values": 864,
                      "max_abs_error": 0, "atol": 1e-4, "rtol": 1e-4}
    for round_id in range(1, 4):
        shift = round_id - 1
        for engine in engines[shift:] + engines[:shift]:
            our_engine = engine == "vtsfm-whole"
            server = {
                "engine": engine, "round": round_id, "directory": f"round-{round_id}-{engine}", "status": "passed",
                "points": [entry], "ownership": {"checks": 2, "foreign_processes": []},
                "settings": {"precision": "fp32", "execution": "eager", "TF32_override": "0"},
                "command": ["--revision", model["model_revision"]],
                "metadata": {"float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False, "gpu": gpu}
                if our_engine else native,
            }
            path = root / server["directory"]
            _save(path / "cleanup.json", {"all_stopped": True})
            ids = ["mismatched"] if change_plan and engine == "fastapi" and round_id == 1 else ["series"]
            plan = [{"case": "case", "item_ids": ids, "offset_s": None}] * 100
            parity = {**quantile_check}
            if change_tolerance and engine == "ray" and round_id == 1:
                parity["atol"] = 1e-3
            duration = .1 if our_engine or engine == "ray" else .07
            samples = [
                {"index": index, "case": "case", "series": 1, "status": "passed", "http_status": 200,
                 "response_item_ids": ids, "latency_s": duration, "sojourn_s": None, "untimed_parity": parity}
                for index in range(100)
            ]
            _save(path / "W1" / "point.json", {
                **entry, "status": "passed", "offered": 100, "completed": 100, "failed": 0, "rejected": 0,
                "elapsed_wall_s": duration * 100, "samples": samples,
                "plan_sha256": _save(path / "W1" / "plan.json", plan),
                "peak_resident_gpu_bytes": 2000, "nvml_samples": [[1, 2000]], "warmed_resident_gpu_bytes": 1000,
            })
            manifest["servers"].append(server)
    _save(root / "manifest.json", manifest)


def test_report_qualifies_matched_rotations_and_keeps_missing_cells(tmp_path):
    _run(tmp_path / "run")
    report = summarize([tmp_path / "run"], "2e13348")
    rows = {(cell["adapter"], cell["workload"], cell["engine"]): cell for cell in report["cells"]}
    moirai = "moirai2"
    assert rows[moirai, "W1", "fastapi"]["completed"] == 300
    assert rows[moirai, "W1", "triton"]["status"] == "missing"
    assert rows[moirai, "W3", "native"]["status"] == "n/a"
    assert not report["coverage_complete"]
    assert {gap["metric"] for gap in report["gap_candidates"]} == {"p95_ms", "p99_ms", "request_s"}
    assert "p50 / p95 / p99 ms" in markdown(report)


def test_report_rejects_unmatched_plans_and_relaxed_parity(tmp_path):
    _run(tmp_path / "run", change_plan=True, change_tolerance=True)
    report = summarize([tmp_path / "run"], "2e13348")
    assert not report["gap_candidates"]
    errors = " ".join(repeat.get("error", "") for row in report["cells"] for repeat in row["repeats"])
    assert "Unmatched HTTP case" in errors
    assert "tolerance/geometry differs" in errors


def test_report_keeps_direct_fifo_offer_and_execution_timing_separate(tmp_path):
    root = tmp_path / "run"
    _run(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["configuration"]["native_fifo_w3"] = True
    entry = {"workload": "W3", "case_group": "W3", "rate": 20, "load": "poisson", "names": ["case"], "directory": "W3-20"}
    for round_id in range(1, 4):
        template = root / f"round-{round_id}-fastapi" / "W1" / "point.json"
        point = json.loads(template.read_text())
        # The synthetic arrivals develop a queue. Direct execution itself stays at 70 ms.
        plan = [{"case": "case", "item_ids": ["series"], "offset_s": index * .05} for index in range(100)]
        for sample in point["samples"]:
            sample.update(http_status=None, sojourn_s=.070 + sample["index"] * .020)
        native = json.loads((root / "native-reference.json").read_text())["metadata"]
        server = {"engine": "native", "round": round_id, "directory": f"round-{round_id}-native", "status": "passed",
                  "points": [entry], "settings": native, "ownership": {"checks": 2, "foreign_processes": []}}
        directory = root / server["directory"]
        _save(directory / "cleanup.json", {"all_stopped": True})
        point.update(**entry, plan_sha256=_save(directory / "W3-20" / "plan.json", plan))
        _save(directory / "W3-20" / "point.json", point)
        manifest["servers"].append(server)
    _save(manifest_path, manifest)
    report = summarize([root], "2e13348")
    fifo = {cell["offered_rate"]: cell for cell in report["cells"]
            if cell["adapter"] == "moirai2" and cell["engine"] == "native" and cell["workload"] == "W3"}
    assert fifo[20]["status"] == "complete"
    assert fifo[20]["boundary"] == "direct FIFO scheduled offer-to-forecast"
    assert fifo[20]["service_time"]["p95_ms"] == 70
    assert fifo[20]["p95_ms"] > 1000
    assert fifo[20]["slo_met"] is None
    assert fifo[10]["status"] == "missing"


def test_compiled_export_needs_matching_provenance_and_remains_optional(tmp_path):
    root = tmp_path / "run"
    _run(root, adapter="toto2")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    # Rename the comparator inside the synthetic evidence, preserving matched W1 plans and launch positions.
    for server in manifest["servers"]:
        if server["engine"] != "fastapi":
            continue
        compiler = dict(format="torchscript-trace", geometry=[1, 2048, 96], atol=1e-4, rtol=1e-4,
                        artifact_sha256="0" * 64, saved_reload_vs_native=["case"] * 4,
                        commit=manifest["commit"], workload_sha256=manifest["case_manifest_sha256"])
        server["engine"] = "triton-compiled"
        server["settings"]["execution"] = "torchscript"
        server["metadata"].update(compiler)
    _save(manifest_path, manifest)
    report = summarize([root], "2e13348")
    compiled = next(cell for cell in report["cells"] if cell["optional"])
    assert compiled["workload"] == "W1" and compiled["status"] == "complete"
    assert any(gap["engine"] == "triton-compiled" for gap in report["gap_candidates"])
    manifest["servers"][1]["metadata"]["commit"] = "other"
    _save(manifest_path, manifest)
    report = summarize([root], "2e13348")
    compiled = next(cell for cell in report["cells"] if cell["optional"])
    assert compiled["status"] == "partial"
    assert not report["gap_candidates"]
    assert any(issue["optional"] and "source revision differs" in issue["error"] for issue in report["issues"])


def test_report_allows_shards_with_compatible_reference_subsets(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    _run(first)
    _run(second)
    path = second / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["servers"] = []
    reference_path = second / "native-reference.json"
    reference = json.loads(reference_path.read_text())
    reference["forecasts"]["extra-case"] = [0]
    manifest["native_reference_sha256"] = _save(reference_path, reference)
    _save(path, manifest)
    report = summarize([first, second], "2e13348")
    assert len(report["sources"]) == 2
    assert not report["issues"]

    reference["forecasts"]["case"] = [1]
    manifest["native_reference_sha256"] = _save(reference_path, reference)
    _save(path, manifest)
    report = summarize([first, second], "2e13348")
    assert len(report["sources"]) == 1
    assert "overlapping native forecast" in report["issues"][0]["error"]
