"""CPU-only coverage of report qualification and comparator eligibility."""

from collections import Counter
import hashlib
import json

import pytest

from benchmarks.engines.report import QUANTILES, _server_error, markdown, summarize


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _run(root, *, change_plan=False, change_tolerance=False, adapter="moirai2",
         engines=("vtsfm-whole", "fastapi", "ray"), durations=None, payload_form=None):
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
    configuration = {}
    if payload_form is not None:
        configuration["payload_form"] = payload_form
    manifest = {
        **model, "commit": revision, "gpu": gpu, "adapter": adapter, "status": "passed",
        "case_manifest_sha256": _save(root / "cases.json", {"cases": cases}),
        "native_reference_sha256": _save(root / "native-reference.json", reference),
        "packages": {"torch": "2.14.0+cu130", "vllm": "0.33.0"}, "configuration": configuration, "servers": [],
    }
    entry = {"workload": "W1", "case_group": "W1", "load": "sequential", "names": ["case"], "directory": "W1"}
    quantile_check = {"series": 1, "prediction_length": 96, "quantile_levels": QUANTILES, "compared_values": 864,
                      "max_abs_error": 0, "atol": 1e-4, "rtol": 1e-4}
    for round_id in range(1, 4):
        shift = (round_id - 1) % len(engines)
        for engine in engines[shift:] + engines[:shift]:
            our_engine = engine.startswith("vtsfm-")
            settings = {"precision": "fp32", "execution": "eager", "TF32_override": "0"}
            if engine == "vtsfm-moirai-univariate":
                settings["attention"] = "univariate"
                settings["launch_environment"] = {"VTSFM_MOIRAI_ATTENTION": "univariate"}
            if payload_form is not None and (our_engine or engine == "fastapi"):
                settings["payload_form"] = payload_form
            server = {
                "engine": engine, "round": round_id, "directory": f"round-{round_id}-{engine}", "status": "passed",
                "points": [entry], "ownership": {"checks": 2, "foreign_processes": []},
                "settings": settings,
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
            duration = durations[engine] if durations is not None else (.1 if our_engine or engine == "ray" else .07)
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


def test_moirai_univariate_is_optional_and_does_not_mask_vtsfm_whole_gap(tmp_path):
    root = tmp_path / "run"
    # Univariate (50 ms) beats FastAPI (70 ms), but must not hide the 30% gap vs vtsfm-whole (100 ms).
    _run(root, engines=("vtsfm-whole", "vtsfm-moirai-univariate", "fastapi"),
         durations={"vtsfm-whole": .1, "fastapi": .07, "vtsfm-moirai-univariate": .05})
    report = summarize([root], "2e13348")
    rows = {(cell["adapter"], cell["workload"], cell["engine"]): cell for cell in report["cells"]}
    univariate = rows["moirai2", "W1", "vtsfm-moirai-univariate"]
    assert univariate["optional"] is True
    assert univariate["status"] == "complete"
    assert univariate["completed"] == 300
    assert "vtsfm-moirai-univariate (optional)" in markdown(report)
    assert {gap["metric"] for gap in report["gap_candidates"]} == {"p95_ms", "p99_ms", "request_s"}
    assert all(gap["engine"] == "fastapi" and gap["vtsfm"] == "vtsfm-whole" for gap in report["gap_candidates"])

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["configuration"]["engines"] = ["vtsfm-whole", "vtsfm-moirai-univariate", "fastapi"]
    manifest["configuration"]["expected_points"] = [
        {"workload": "W1", "case_group": "W1", "load": "sequential"},
        {"workload": "W2", "case_group": "W2", "load": "sequential"},
    ]
    _save(manifest_path, manifest)
    report = summarize([root], "2e13348")
    rows = {(cell["adapter"], cell["workload"], cell["engine"]): cell for cell in report["cells"]}
    assert rows["moirai2", "W2", "vtsfm-moirai-univariate"]["optional"] is True
    assert rows["moirai2", "W2", "vtsfm-moirai-univariate"]["status"] == "missing"


def test_server_error_rejects_mismatched_moirai_attention(tmp_path):
    root = tmp_path / "run"
    _run(root, engines=("vtsfm-whole", "vtsfm-moirai-univariate", "fastapi"))
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    univariate_server = next(server for server in manifest["servers"]
                             if server["engine"] == "vtsfm-moirai-univariate")
    univariate_server["settings"]["attention"] = "upstream"
    with pytest.raises(ValueError, match="univariate attention"):
        _server_error(root, univariate_server, "vtsfm-moirai-univariate", manifest)

    whole_server = next(server for server in manifest["servers"] if server["engine"] == "vtsfm-whole")
    whole_server["settings"]["attention"] = "univariate"
    with pytest.raises(ValueError, match="upstream default"):
        _server_error(root, whole_server, "vtsfm-whole", manifest)

    _save(manifest_path, manifest)
    report = summarize([root], "2e13348")
    assert any(issue["optional"] and "univariate attention" in issue["error"] for issue in report["issues"])
    assert any(not issue["optional"] and "upstream default" in issue["error"] for issue in report["issues"])

    whole_server["settings"]["attention"] = "upstream"
    whole_server["settings"]["launch_environment"] = {"VTSFM_MOIRAI_ATTENTION": "univariate"}
    with pytest.raises(ValueError, match="upstream default"):
        _server_error(root, whole_server, "vtsfm-whole", manifest)


def test_report_rejects_mixed_payload_forms_and_accepts_matched_base64(tmp_path):
    first_b64, second_b64, json_root = tmp_path / "b64-1", tmp_path / "b64-2", tmp_path / "json"
    _run(first_b64, engines=("vtsfm-whole", "fastapi"), payload_form="base64")
    _run(second_b64, engines=("vtsfm-whole", "fastapi"), payload_form="base64")
    _run(json_root, engines=("vtsfm-whole", "fastapi"))

    path = second_b64 / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["servers"] = []
    _save(path, manifest)

    report = summarize([first_b64, second_b64], "2e13348")
    assert len(report["sources"]) == 2
    assert not report["issues"]
    assert report["payload_form"] == "base64"
    rendered = markdown(report)
    assert "Payload form: `base64`." in rendered
    assert "payload `base64`" in rendered

    mixed = summarize([json_root, first_b64], "2e13348")
    assert len(mixed["sources"]) == 1
    assert len(mixed["issues"]) == 1
    assert "Payload form differs" in mixed["issues"][0]["error"]
    assert not mixed["issues"][0].get("optional")
    assert not mixed["coverage_complete"]

    mixed_reverse = summarize([first_b64, json_root], "2e13348")
    assert len(mixed_reverse["sources"]) == 1
    assert "Payload form differs" in mixed_reverse["issues"][0]["error"]


def test_wide_servers_never_hide_a_baseline_lead_over_the_four_slot_server(tmp_path):
    # FastAPI beats the four-slot server; a much faster 16-slot server must not mask that.
    _run(tmp_path / "run", engines=("vtsfm-whole", "vtsfm-whole-wide", "fastapi"),
         durations={"vtsfm-whole": .1, "vtsfm-whole-wide": .01, "fastapi": .07})
    report = summarize([tmp_path / "run"], "2e13348")
    assert not any(cell["engine"] == "vtsfm-whole-wide" for cell in report["cells"])
    assert len(report["excluded_servers"]) == 3
    leads = {(gap["engine"], gap["vtsfm"], gap["metric"]) for gap in report["gap_candidates"]}
    assert ("fastapi", "vtsfm-whole", "request_s") in leads


W6_SHAPES = ((1, 128, 128), (2, 128, 513), (1, 512, 129), (2, 512, 1024))
W6_NAMES = [f"metropt-b{rows}-c{context}-h{horizon}" for rows, context, horizon in W6_SHAPES]
W6_PATTERN = (3, 0, 3, 1, 2, 1, 2, 0)


def _add_w6(root, *, engines=("native", "vtsfm-whole", "fastapi", "ray"), change=None, edit_cases=None, change_rounds=(1,)):
    """Add 100-request W6 points to every server of a synthetic run."""
    manifest = json.loads((root / "manifest.json").read_text())
    cases = json.loads((root / "cases.json").read_text())["cases"]
    w6_cases = [{"name": name, "data": {"inputs": [{"target": [0] * context} for _ in range(rows)],
                                        "parameters": {"prediction_length": horizon}}}
                for name, (rows, context, horizon) in zip(W6_NAMES, W6_SHAPES)]
    if edit_cases is not None:
        edit_cases(w6_cases)
    cases += w6_cases
    reference = json.loads((root / "native-reference.json").read_text())
    reference["forecasts"].update(dict.fromkeys(W6_NAMES, []))
    manifest["case_manifest_sha256"] = _save(root / "cases.json", {"cases": cases})
    manifest["native_reference_sha256"] = _save(root / "native-reference.json", reference)
    http = {"workload": "W6", "case_group": "W6", "rate": None, "load": "mixed-burst", "names": W6_NAMES}
    direct = {**http, "load": "sequential"}
    manifest["configuration"].update(engines=list(engines), expected_points=[http], native_expected_points=[direct])
    for round_id in range(1, 4):
        manifest["servers"].append({
            "engine": "native", "round": round_id, "directory": f"round-{round_id}-native", "status": "passed",
            "points": [], "settings": reference["metadata"], "ownership": {"checks": 2, "foreign_processes": []}})
        _save(root / f"round-{round_id}-native" / "cleanup.json", {"all_stopped": True})
    for server in manifest["servers"]:
        native = server["engine"] == "native"
        plan, samples = [], []
        for index in range(100):
            case = W6_PATTERN[index % len(W6_PATTERN)]
            rows, _, horizon = W6_SHAPES[case]
            ids = [f"request-{index}/row-{row}" for row in range(rows)]
            plan.append({"case": W6_NAMES[case], "item_ids": ids,
                         "offset_s": None if native else index // 16 * .25})
            # Longer forecasts take longer. HTTP adds queueing after the scheduled offer.
            latency = .01 * (case + 1)
            samples.append({
                "index": index, "case": W6_NAMES[case], "series": rows, "status": "passed",
                "http_status": None if native else 200, "response_item_ids": ids, "latency_s": latency,
                "sojourn_s": None if native else latency + .1,
                **({} if native else {"offset_s": index // 16 * .25}),
                "untimed_parity": {"series": rows, "prediction_length": horizon, "quantile_levels": QUANTILES,
                                   "compared_values": rows * horizon * 9, "max_abs_error": 0,
                                   "atol": 1e-4, "rtol": 1e-4}})
        if change is not None and server["engine"] == "ray" and server["round"] in change_rounds:
            change(plan, samples)
        entry = {**(direct if native else http), "directory": "W6"}
        path = root / server["directory"] / "W6"
        statuses = Counter(sample["status"] for sample in samples)
        _save(path / "point.json", {
            **entry, "status": "passed", "offered": 100, "completed": statuses["passed"], "failed": 0,
            "rejected": statuses["rejected"],
            "elapsed_wall_s": 5., "samples": samples, "plan_sha256": _save(path / "plan.json", plan),
            "peak_resident_gpu_bytes": 2000, "nvml_samples": [[1, 2000]], "warmed_resident_gpu_bytes": 1000})
        server["points"].append(entry)
    _save(root / "manifest.json", manifest)


def test_report_adds_w6_by_request_size_only_when_a_run_schedules_it(tmp_path):
    _run(tmp_path / "archived")
    archived = summarize([tmp_path / "archived"], "2e13348")
    assert not any(cell["workload"] == "W6" for cell in archived["cells"])
    assert "W6 by request size" not in markdown(archived)

    _run(tmp_path / "run")
    _add_w6(tmp_path / "run", engines=("native", "vtsfm-whole", "fastapi", "ray", "triton"))
    report = summarize([tmp_path / "run"], "2e13348")
    rows = {cell["engine"]: cell for cell in report["cells"] if cell["workload"] == "W6"}
    assert {cell["adapter"] for cell in report["cells"] if cell["workload"] == "W6"} == {"moirai2"}
    assert [rows[engine]["status"] for engine in ("native", "vtsfm-whole", "fastapi", "ray")] == ["complete"] * 4
    # A scheduled engine without W6 evidence stays visible.
    assert rows["triton"]["status"] == "missing"
    assert rows["native"]["boundary"] == "direct model-only"
    assert rows["ray"]["boundary"] == "HTTP scheduled offer-to-reply"
    ray = rows["ray"]
    assert (ray["completed"], ray["rejected"], ray["failed"]) == (300, 0, 0)
    assert ray["request_s"] == pytest.approx(20) and ray["series_s"] == pytest.approx(30.2)
    # 100 requests are twelve passes over the eight-case order plus its first four cases (3, 0, 3, 1).
    assert {name: shape["completed"] for name, shape in ray["by_case"].items()} == dict(
        zip(W6_NAMES, (75, 75, 72, 78)))
    assert [ray["by_case"][name]["p99_ms"] for name in W6_NAMES] == pytest.approx([110, 120, 130, 140])
    assert rows["native"]["by_case"][W6_NAMES[0]]["p50_ms"] == pytest.approx(10)
    # The 78 two-series requests of the longest size finish within the pooled 15 s.
    longest = ray["by_case"][W6_NAMES[3]]
    assert (longest["request_s"], longest["series_s"]) == pytest.approx((5.2, 10.4))
    # The sizes share the overall denominator, so their rates add up to the overall rates.
    assert sum(shape["request_s"] for shape in ray["by_case"].values()) == pytest.approx(ray["request_s"])
    assert sum(shape["series_s"] for shape in ray["by_case"].values()) == pytest.approx(ray["series_s"])
    rendered = markdown(report)
    assert "## W6\n" in rendered and "## W6 by request size" in rendered
    assert f"| moirai2 | ray | {W6_NAMES[3]} | 78 / 78 | 5.20 | 10.40 | 140.00 / 140.00 / 140.00 |" in rendered


def _swap_cases(plan, samples):
    plan[0], plan[1] = plan[1], plan[0]
    samples[0], samples[1] = {**samples[1], "index": 0}, {**samples[0], "index": 1}


def _spread_offers(plan, samples):
    for index, item in enumerate(plan):
        item["offset_s"] = index * .001


def _misroute(plan, samples):
    samples[4]["response_item_ids"] = samples[5]["response_item_ids"]


def _replay_off_plan(plan, samples):
    # The plan keeps its bursts, but the replay offered every request 1 ms apart.
    for index, sample in enumerate(samples):
        sample["offset_s"] = index * .001


@pytest.mark.parametrize("change, error", [
    (_swap_cases, "W6 case order differs from the fixed mixed sequence"),
    (_spread_offers, "W6 arrivals differ from 16 offers every 250 ms"),
    (_misroute, "Response item IDs differ from the plan"),
    (_replay_off_plan, "W6 recorded offers differ from the planned bursts"),
])
def test_report_rejects_a_w6_repeat_off_the_fixed_schedule(tmp_path, change, error):
    _run(tmp_path / "run")
    _add_w6(tmp_path / "run", change=change)
    report = summarize([tmp_path / "run"], "2e13348")
    rows = {cell["engine"]: cell for cell in report["cells"] if cell["workload"] == "W6"}
    assert rows["ray"]["status"] == "partial" and rows["ray"]["qualified_rounds"] == 2
    assert [repeat["error"] for repeat in rows["ray"]["repeats"] if "error" in repeat] == [error]
    assert rows["fastapi"]["status"] == "complete"
    assert not report["coverage_complete"]


def _shorten_second_history(cases):
    cases[1]["data"]["inputs"][1]["target"] = [0] * 127


def _empty_inputs(cases):
    cases[1]["data"]["inputs"] = []


@pytest.mark.parametrize("edit", [_shorten_second_history, _empty_inputs])
def test_report_checks_every_w6_history_against_the_pinned_sizes(tmp_path, edit):
    _run(tmp_path / "run")
    _add_w6(tmp_path / "run", edit_cases=edit)
    report = summarize([tmp_path / "run"], "2e13348")
    rows = [cell for cell in report["cells"] if cell["workload"] == "W6"]
    assert rows and all(cell["status"] != "complete" for cell in rows)
    errors = {repeat.get("error") for cell in rows for repeat in cell["repeats"]}
    assert errors == {"W6 cases differ from the pinned mixed sizes"}


def _reject_longest(plan, samples):
    for sample in samples:
        if sample["case"] == W6_NAMES[3]:
            sample.update(status="rejected", http_status=503, latency_s=None, sojourn_s=None)


def test_w6_sizes_with_no_completions_stay_visible(tmp_path):
    _run(tmp_path / "run")
    # Every repeat rejects all 26 B2/C512/H1024 offers with HTTP 503.
    _add_w6(tmp_path / "run", change=_reject_longest, change_rounds=(1, 2, 3))
    report = summarize([tmp_path / "run"], "2e13348")
    ray = next(cell for cell in report["cells"] if cell["workload"] == "W6" and cell["engine"] == "ray")
    assert ray["rejected"] == 78
    assert ray["by_case"][W6_NAMES[3]] == {"offered": 78, "completed": 0, "request_s": 0.0, "series_s": 0.0}
    assert f"| moirai2 | ray | {W6_NAMES[3]} | 0 / 78 | 0.00 | 0.00 | — / — / — |" in markdown(report)
