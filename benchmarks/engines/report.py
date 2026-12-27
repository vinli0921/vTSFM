"""Summarize the offline evidence for the #51 cross-engine A100 benchmark."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


ADAPTER_ROWS = {"timesfm25": 16, "toto2": 16, "moirai2": 8}
RATES = (5, 10, 20, 40, 80, 160)
QUANTILES = [level / 10 for level in range(1, 10)]
SLO_MS = 500
MIN_REPEATS = 3
MIN_REQUESTS = 100
HTTP_BASELINES = ("fastapi", "ray", "triton")
COMPILED_ENGINE = "triton-compiled"
MOIRAI_UNIVARIATE_ENGINE = "vtsfm-moirai-univariate"
# Wider-ceiling servers (16 slots) are not matched against four-slot baselines. Summarize them separately.
WIDE_ENGINE = "vtsfm-whole-wide"
OPTIONAL_ENGINES = (COMPILED_ENGINE, MOIRAI_UNIVARIATE_ENGINE)
BASE64_ENGINES = ("vtsfm-whole", "vtsfm-continuous", MOIRAI_UNIVARIATE_ENGINE, "fastapi")
PAYLOAD_FORMS = ("json", "base64")
# W6 contract: 16 offers every 250 ms, mixed (series, history, horizon) sizes in this case order.
W6_BURST_SIZE = 16
W6_BURST_INTERVAL_S = .25
W6_PATTERN = (3, 0, 3, 1, 2, 1, 2, 0)
W6_SHAPES = ((1, 128, 128), (2, 128, 513), (1, 512, 129), (2, 512, 1024))
MIB = 1024 ** 2


def _read(path):
    return json.loads(path.read_text())


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _verified(path, expected):
    raw = path.read_bytes()
    data = json.loads(raw)
    if expected not in {_digest(raw), _digest(_canonical(data)),
                        _digest(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())}:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _quantiles(values):
    if not values:
        return {}
    cuts = statistics.quantiles(values, n=100, method="inclusive") if len(values) > 1 else [values[0]] * 99
    return {f"p{percentile}_ms": cuts[percentile - 1] for percentile in (50, 95, 99)}


def _engine(name):
    return "vtsfm-whole" if name == "vtsfm" else name


def _point_key(point):
    return point["workload"], point["case_group"], point.get("rate"), point["load"]


def _required(adapter):
    points = [("W1", "W1", None, "sequential"), ("W2", "W2", None, "sequential")]
    points.extend(("W3", "W3", rate, "poisson") for rate in RATES)
    if adapter != "toto2":
        points.append(("W4", "W4", None, "burst"))
        points.extend(
            ("W5", f"metropt-b{ADAPTER_ROWS[adapter]}-c{width}-h96", None, "sequential")
            for width in (512, 2048, 7168)
        )
    for point in points:
        yield "native", (*point[:3], "sequential") if point[0] == "W4" else point
        yield "vtsfm-whole", point
        if adapter == "timesfm25":
            yield "vtsfm-continuous", point
        for engine in HTTP_BASELINES:
            yield engine, point


def _check_parity(sample, case, series):
    parity = sample["untimed_parity"]
    horizon = case["data"]["parameters"]["prediction_length"]
    _require(
        parity.get("passed", True) is True and parity["atol"] == parity["rtol"] == 1e-4
        and parity["series"] == series and parity["prediction_length"] == horizon
        and parity["quantile_levels"] == QUANTILES and parity["compared_values"] == series * horizon * 9
        and _finite(parity["max_abs_error"]),
        "Native parity failed or the recorded tolerance/geometry differs",
    )
    return parity["max_abs_error"]


def _point(directory, entry, engine, cases):
    point = _read(directory / "point.json")
    _require(point["status"] == "passed" and not point.get("parity_failures"), "Point failed timing/parity validation")
    _require(_point_key(point) == _point_key(entry), "Point geometry/load differs from its manifest entry")
    plan = _verified(directory / "plan.json", point["plan_sha256"])
    samples = sorted(point["samples"], key=lambda sample: sample["index"])
    _require(len(samples) == len(plan) == point["offered"] >= MIN_REQUESTS,
             "Incomplete plan or fewer than 100 requests (smoke only)")
    _require([sample["index"] for sample in samples] == list(range(len(plan))), "Missing or duplicate sample index")
    native = engine == "native"
    sequential = entry["load"] == "sequential"
    offsets = [item["offset_s"] for item in plan]
    if entry["workload"] == "W6":
        names = entry["names"]
        _require(entry["load"] == ("sequential" if native else "mixed-burst"), "W6 load differs from mixed bursts")
        # Check the row count before indexing, then every history: a ragged row can
        # change batching and so the workload being compared.
        _require(len(names) == len(W6_SHAPES) and all(
            len(inputs := cases[name]["data"]["inputs"]) == rows
            and all(len(item["target"]) == context for item in inputs)
            and cases[name]["data"]["parameters"]["prediction_length"] == horizon
            for name, (rows, context, horizon) in zip(names, W6_SHAPES)), "W6 cases differ from the pinned mixed sizes")
        _require([item["case"] for item in plan] == [names[W6_PATTERN[index % len(W6_PATTERN)]]
                                                     for index in range(len(plan))],
                 "W6 case order differs from the fixed mixed sequence")
    if sequential:
        _require(all(offset is None for offset in offsets), "Sequential plan has a scheduled arrival")
    elif entry["load"] == "mixed-burst":
        _require(all(_finite(offset) and math.isclose(offset, index // W6_BURST_SIZE * W6_BURST_INTERVAL_S,
                                                      abs_tol=1e-9)
                     for index, offset in enumerate(offsets)), "W6 arrivals differ from 16 offers every 250 ms")
    else:
        _require(all(_finite(offset) for offset in offsets) and offsets[0] == 0
                 and all(a < b for a, b in zip(offsets, offsets[1:])), "Invalid scheduled arrivals")
        if entry["load"] == "burst":
            _require(all(math.isclose(offset, index * .001, abs_tol=1e-9)
                         for index, offset in enumerate(offsets)), "W4 arrivals differ from the fixed 1 ms burst")

    latencies, service_latencies, errors, counts = [], [], [], Counter()
    by_case = defaultdict(list)
    served_series = 0
    for sample, item in zip(samples, plan, strict=True):
        name, ids = item["case"], item["item_ids"]
        series = len(ids)
        case = cases[name]
        _require(name in entry["names"] and name == sample["case"] and series == sample["series"] > 0
                 and series == len(case["data"]["inputs"]), "The measured case or row count differs from the plan")
        if engine == COMPILED_ENGINE:
            _require(series == 1 and len(case["data"]["inputs"][0]["target"]) == 2048
                     and case["data"]["parameters"]["prediction_length"] == 96,
                     "Optional export was measured outside B1/C2048/H96")
        if entry["workload"] == "W6" and not sequential:
            # Sojourn times count from the recorded offer, so it must follow the W6 plan.
            _require(_finite(sample.get("offset_s")) and math.isclose(sample["offset_s"], item["offset_s"], abs_tol=1e-9),
                     "W6 recorded offers differ from the planned bursts")
        status = sample["status"]
        counts[status] += 1
        if status == "rejected":
            _require(not native and sample["http_status"] in (429, 503), "Invalid overload rejection")
            continue
        _require(status == "passed" and sample["http_status"] == (None if native else 200), "Request failed")
        if "response_item_ids" in sample:
            _require(sample["response_item_ids"] == ids, "Response item IDs differ from the plan")
        elapsed = sample["latency_s"]
        wall = elapsed if sequential else sample["sojourn_s"]
        _require(_finite(elapsed) and elapsed > 0 and _finite(wall) and wall + 1e-9 >= elapsed,
                 "Invalid submit-to-reply or offer-to-reply timing")
        latencies.append(wall * 1000)
        by_case[name].append(wall * 1000)
        if native and not sequential:
            service_latencies.append(elapsed * 1000)
        errors.append(_check_parity(sample, case, series))
        served_series += series
    _require((counts["passed"], counts["rejected"], counts["failed"])
             == (point["completed"], point["rejected"], point["failed"]), "Recorded totals differ from raw samples")
    elapsed = point["elapsed_wall_s"]
    _require(_finite(elapsed) and elapsed > 0, "Invalid throughput denominator")
    nvml = point["nvml_samples"]
    peak = point["peak_resident_gpu_bytes"]
    _require(nvml and all(len(pair) == 2 and all(_finite(v) for v in pair) for pair in nvml)
             and peak == max(pair[1] for pair in nvml), "Sampled peak disagrees with NVML evidence")
    metrics = _quantiles(latencies)
    memory = {
        "warmed_nvml_mib": point.get("warmed_resident_gpu_bytes"),
        "peak_nvml_mib": peak,
        "warmed_allocated_mib": (point.get("worker_before") or {}).get("allocated_bytes"),
        "warmed_reserved_mib": (point.get("worker_before") or {}).get("reserved_bytes"),
        "peak_allocated_mib": (point.get("worker_after") or {}).get("peak_allocated_bytes"),
        "peak_reserved_mib": (point.get("worker_after") or {}).get("peak_reserved_bytes"),
    }
    return {
        "source": str(directory), "offered": len(plan), "completed": counts["passed"],
        "rejected": counts["rejected"], "failed": counts["failed"], "served_series": served_series,
        "wall_s": elapsed, "request_s": counts["passed"] / elapsed, "series_s": served_series / elapsed,
        "realized_offer_s": None if sequential or offsets[-1] == offsets[0]
        else (len(plan) - 1) / (offsets[-1] - offsets[0]),
        "_latencies_by_case": dict(by_case), "_offered_by_case": Counter(item["case"] for item in plan),
        "_series_by_case": {item["case"]: len(item["item_ids"]) for item in plan},
        "slo_met": None if native or entry["workload"] != "W3" else
        counts["passed"] == len(plan) and metrics["p99_ms"] <= SLO_MS,
        "max_abs_error": max(errors, default=None), "_latencies": latencies, "_service_latencies": service_latencies,
        "plan_sha256": _digest(_canonical([(item["case"], item["item_ids"], item["offset_s"]) for item in plan])),
        **metrics, **{key: value / MIB if _finite(value) else None for key, value in memory.items()},
    }


def _check_upstream(metadata, manifest):
    _require((metadata["model_id"], metadata["model_revision"]) == (manifest["model_id"], manifest["model_revision"]),
             "Upstream checkpoint disagrees with the run")
    runtime = metadata["runtime"]
    _require(runtime["precision"] == "fp32" and runtime["float32_matmul_precision"] == "highest"
             and runtime["torch_allow_tf32"] is False and runtime["nvidia_tf32_override"] == "0",
             "Upstream precision differs from eager FP32")
    _check_gpu(runtime["uuid"], manifest)


def _check_gpu(uuid, manifest):
    normalized = lambda value: value.lower().removeprefix("gpu-")
    _require(normalized(uuid) == normalized(manifest["gpu"]["uuid"]), "Worker ran on a different GPU")


def _server_error(root, server, engine, manifest):
    if server["status"] not in ("passed", "partial"):
        return server.get("error") or f"Server status: {server['status']}"
    ownership = server.get("ownership") or {}
    if not ownership.get("checks") or ownership.get("foreign_processes"):
        return "Missing or contended GPU ownership evidence"
    cleanup = _read(root / server["directory"] / "cleanup.json")
    if not cleanup.get("all_stopped") or cleanup.get("errors"):
        return "Owned processes did not clean up"
    expected_form = manifest["configuration"].get("payload_form", "json")
    recorded_form = (server.get("settings") or {}).get("payload_form")
    if engine != "native":
        if expected_form == "base64":
            _require(engine in BASE64_ENGINES, "Compact base64 payload requires FastAPI or vTSFM")
        if recorded_form is not None:
            _require(recorded_form == expected_form, "Server payload form differs from the run configuration")
    if engine.startswith("vtsfm-"):
        settings = server["settings"]
        metadata = server["metadata"]
        _require(settings["precision"] == "fp32" and settings["execution"] == "eager"
                 and str(settings["TF32_override"]) == "0" and metadata["float32_matmul_precision"] == "highest"
                 and metadata["cuda_matmul_allow_tf32"] is False, "vTSFM precision differs from eager FP32")
        _require(bool(settings.get("continuous_batching")) == (engine == "vtsfm-continuous"),
                 "vTSFM execution mode differs from its label")
        attention = settings.get("attention")
        launch_attention = (settings.get("launch_environment") or {}).get("VTSFM_MOIRAI_ATTENTION")
        if engine == MOIRAI_UNIVARIATE_ENGINE:
            _require(manifest["adapter"] == "moirai2" and attention == "univariate"
                     and launch_attention in (None, "univariate"),
                     "Moirai univariate arm requires moirai2 with univariate attention")
        else:
            _require(attention in (None, "upstream") and launch_attention in (None, "upstream"),
                     "vTSFM attention mode differs from upstream default")
        command = server["command"]
        _require(command[command.index("--revision") + 1] == manifest["model_revision"],
                 "vTSFM launched a different checkpoint")
        _check_gpu(metadata["gpu"]["uuid"], manifest)
    else:
        metadata = server["settings"] if engine == "native" else server["metadata"]
        upstream = metadata.get("native", metadata)
        _check_upstream(upstream, manifest)
        if engine == COMPILED_ENGINE:
            _require(manifest["adapter"] in ("timesfm25", "toto2")
                     and server["settings"]["execution"] == "torchscript" and upstream["format"] == "torchscript-trace"
                     and upstream["geometry"] == [1, 2048, 96] and upstream["rtol"] == upstream["atol"] == 1e-4
                     and upstream["workload_sha256"] == manifest["case_manifest_sha256"]
                     and len(upstream["artifact_sha256"]) == 64 and len(upstream["saved_reload_vs_native"]) == 4,
                     "Optional export does not have matching fixed-geometry parity or provenance")
            _require(upstream["commit"] == manifest["commit"], "Optional export source revision differs")
    return None


def _source(root, revision):
    manifest = _read(root / "manifest.json")
    _require(manifest["commit"].startswith(revision) and not manifest.get("working_tree_changes"),
             "Runtime revision differs or runtime checkout was dirty")
    _require("A100" in manifest["gpu"]["name"], "This comparison targets the A100")
    _require(manifest["adapter"] in ADAPTER_ROWS, "Unsupported adapter")
    _require(not manifest["configuration"].get("diagnostic"), "Diagnostic run excluded from primary timings")
    cases = _verified(root / "cases.json", manifest["case_manifest_sha256"])
    reference = _verified(root / "native-reference.json", manifest["native_reference_sha256"])
    metadata = reference["metadata"]
    _check_upstream(metadata, manifest)
    _require(not reference["errors"], "Independent native reference has errors")
    return manifest, cases, reference


def _aggregate(adapter, engine, key, repeats, native_fifo_w3):
    # A complete set of repeats can include rejected requests. The W3 SLO
    # also requires every request to finish in each repeat.
    workload, case, rate, load = key
    accepted = [repeat for repeat in repeats if "error" not in repeat]
    round_ids = [repeat["round"] for repeat in accepted]
    complete = len(round_ids) >= MIN_REPEATS and len(round_ids) == len(set(round_ids)) == len(repeats)
    status = "complete" if complete else "partial" if accepted else "failed" if repeats else "missing"
    native_fifo = engine == "native" and workload == "W3"
    if native_fifo and not native_fifo_w3 and not repeats:
        status = "n/a"
    row = {
        "adapter": adapter, "engine": engine, "workload": workload, "case": case, "offered_rate": rate,
        "boundary": "direct FIFO scheduled offer-to-forecast" if native_fifo else
        "direct model-only" if engine == "native" else
        "HTTP submit-to-reply" if load == "sequential" else "HTTP scheduled offer-to-reply",
        "status": status, "optional": engine in OPTIONAL_ENGINES, "qualified_rounds": len(accepted),
        "repeats": [{key: value for key, value in repeat.items() if not key.startswith("_")} for repeat in repeats],
    }
    if accepted:
        # Pool individual latencies. Use the total wall time for throughput.
        elapsed = sum(repeat["wall_s"] for repeat in accepted)
        for metric in ("offered", "completed", "rejected", "failed"):
            row[metric] = sum(repeat[metric] for repeat in accepted)
        row.update(_quantiles([latency for repeat in accepted for latency in repeat["_latencies"]]))
        row["request_s"] = row["completed"] / elapsed
        row["series_s"] = sum(repeat["served_series"] for repeat in accepted) / elapsed
        if workload == "W6":
            # Short and long requests share each burst. Report each size on its own.
            # Start from every offered size so a size whose requests were all rejected
            # stays visible with zero completions and no percentiles.
            pooled = {name: [] for repeat in accepted for name in repeat["_offered_by_case"]}
            offered = Counter()
            for repeat in accepted:
                offered.update(repeat["_offered_by_case"])
                for name, values in repeat["_latencies_by_case"].items():
                    pooled[name].extend(values)
            # Each size's rates use the same pooled wall time as the overall rates,
            # so the sizes add up to them. A fully rejected size reports zero.
            series = {name: count for repeat in accepted for name, count in repeat["_series_by_case"].items()}
            row["by_case"] = {name: {"offered": offered[name], "completed": len(values),
                                     "request_s": len(values) / elapsed,
                                     "series_s": len(values) * series[name] / elapsed, **_quantiles(values)}
                              for name, values in sorted(pooled.items())}
        row["slo_met"] = complete and all(repeat["slo_met"] for repeat in accepted) if workload == "W3" and not native_fifo else None
        if native_fifo:
            row["service_time"] = _quantiles([sample for repeat in accepted for sample in repeat["_service_latencies"]])
        for metric in ("warmed_nvml_mib", "peak_nvml_mib", "warmed_allocated_mib", "warmed_reserved_mib",
                       "peak_allocated_mib", "peak_reserved_mib", "max_abs_error"):
            row[metric] = max((repeat[metric] for repeat in accepted if repeat[metric] is not None), default=None)
        row["repeat_ranges"] = {
            metric: [min(values), max(values)]
            for metric in ("request_s", "p95_ms", "p99_ms", "realized_offer_s")
            if (values := [repeat[metric] for repeat in accepted if repeat.get(metric) is not None])
        }
    return row


def _gap_candidates(rows):
    """Compare each HTTP baseline with the best matched vTSFM result for each metric."""
    groups = defaultdict(dict)
    for row in rows:
        rotated = len({repeat.get("http_position") for repeat in row["repeats"]}) >= MIN_REPEATS
        if row["engine"] != "native" and row["status"] == "complete" and row["completed"] == row["offered"] and rotated:
            groups[row["adapter"], row["workload"], row["case"], row["offered_rate"]][row["engine"]] = row
    candidates = []
    for group, engines in groups.items():
        ours = [row for name, row in engines.items() if name.startswith("vtsfm-") and name not in OPTIONAL_ENGINES]
        for baseline in (row for name, row in engines.items() if name in (*HTTP_BASELINES, COMPILED_ENGINE)):
            plans = {r["round"]: r["plan_sha256"] for r in baseline["repeats"]}
            matched = [row for row in ours if {r["round"]: r["plan_sha256"] for r in row["repeats"]} == plans]
            if not matched:
                continue
            for metric in ("p95_ms", "p99_ms", "request_s", "peak_nvml_mib"):
                lower = metric != "request_s"
                vtsfm = (min if lower else max)(matched, key=lambda row: row[metric])
                control, contender = vtsfm[metric], baseline[metric]
                improvement = (control - contender if lower else contender - control) / control if control else 0
                if improvement >= .10:
                    candidates.append(dict(adapter=group[0], workload=group[1], case=group[2], offered_rate=group[3],
                                           engine=baseline["engine"], vtsfm=vtsfm["engine"], metric=metric,
                                           baseline=contender, vtsfm_value=control, improvement_pct=100 * improvement))
    return candidates


def summarize(roots, revision):
    """Check the run records and report failed, partial and missing cells alongside valid results."""
    sources, issues, startup, excluded = [], [], [], []
    records, identity, plans, native_plans = defaultdict(list), {}, defaultdict(list), defaultdict(list)
    reference_hashes = defaultdict(dict)
    optional, declared = set(), set()
    native_fifo_w3 = False
    cohort = None
    cohort_payload_form = None
    for root in roots:
        try:
            manifest, case_doc, reference = _source(root, revision)
            adapter = manifest["adapter"]
            gpu = manifest["gpu"]
            payload_form = manifest["configuration"].get("payload_form", "json")
            _require(payload_form in PAYLOAD_FORMS, f"Unsupported payload form: {payload_form!r}")
            common = (manifest["commit"], gpu["uuid"], gpu["driver"], manifest["packages"]["torch"],
                      manifest["packages"]["vllm"])
            current = (manifest["case_manifest_sha256"], manifest["model_id"], manifest["model_revision"],
                       manifest["packages"])
            forecasts = {name: _digest(_canonical(forecast)) for name, forecast in reference["forecasts"].items()}
            _require(cohort is None or common == cohort, "Revision, GPU, driver, or Torch/vLLM pins differ")
            _require(cohort_payload_form is None or payload_form == cohort_payload_form,
                     "Payload form differs across source runs")
            _require(adapter not in identity or current == identity[adapter],
                     "Shards differ in cases, checkpoint, or package pins")
            previous = reference_hashes[adapter]
            _require(all(previous[name] == forecasts[name] for name in previous.keys() & forecasts.keys()),
                     "Shards disagree on an overlapping native forecast")
            cases = {case["name"]: case for case in case_doc["cases"] if case["name"] in forecasts}
            previous.update(forecasts)
            identity[adapter] = current
            cohort = common
            cohort_payload_form = payload_form
        except (OSError, ValueError, TypeError, KeyError) as error:
            issues.append({"source": str(root), "error": str(error)})
            continue
        config = manifest["configuration"]
        native_fifo_w3 |= bool(config.get("native_fifo_w3") or any(
            point["workload"] == "W3" for point in config.get("native_expected_points", ())))
        # W6 is outside the archived mandatory matrix. A run that schedules it must still complete it.
        for engines, points in ((("native",), config.get("native_expected_points", ())),
                                (config.get("engines", ()), config.get("expected_points", ()))):
            declared.update(
                (adapter, _engine(engine), _point_key(point)) for point in points if point["workload"] == "W6"
                for engine in engines if engine in config.get("engines", ()) and engine not in OPTIONAL_ENGINES
                and (engine == "native") == (point["load"] == "sequential")
            )
        if COMPILED_ENGINE in config.get("engines", ()):
            optional.update(
                (adapter, COMPILED_ENGINE, _point_key(point)) for point in config["expected_points"]
                if point["workload"] in ("W1", "W3")
            )
        if MOIRAI_UNIVARIATE_ENGINE in config.get("engines", ()):
            optional.update(
                (adapter, MOIRAI_UNIVARIATE_ENGINE, _point_key(point))
                for point in config.get("expected_points", ())
            )
        sources.append({
            "path": str(root), "adapter": adapter, "commit": manifest["commit"], "gpu": gpu,
            "packages": manifest["packages"], "model": manifest["model_id"], "checkpoint": manifest["model_revision"],
            "case_sha256": current[0], "reference_sha256": manifest["native_reference_sha256"],
            "omitted_workloads": case_doc.get("omitted_workloads", {}), "status": manifest["status"],
            "payload_form": payload_form, "configuration": manifest["configuration"],
        })
        native_startup = (reference["metadata"] or {}).get("model_startup_s")
        if native_startup is not None:
            startup.append(dict(adapter=adapter, engine="native", round=None, ready_s=None,
                                first_success_s=None, model_construction_s=native_startup, source=str(root)))
        order_positions = Counter()
        for server in manifest["servers"]:
            engine, round_id = _engine(server["engine"]), server["round"]
            directory = root / server["directory"]
            http_position = None
            if engine != "native":
                http_position = order_positions[round_id]
                order_positions[round_id] += 1
            if engine == WIDE_ENGINE:
                # A faster 16-slot result would hide a baseline's lead over the four-slot server.
                excluded.append({"source": str(directory), "engine": engine,
                                 "reason": "Wider-ceiling server; summarize separately"})
                continue
            try:
                server_error = _server_error(root, server, engine, manifest)
            except (OSError, ValueError, TypeError, KeyError) as error:
                server_error = str(error)
            if server_error:
                issues.append({"source": str(directory), "error": server_error,
                               "optional": engine in OPTIONAL_ENGINES})
            if engine != "native":
                startup.append(dict(adapter=adapter, engine=engine, round=round_id, source=str(directory),
                                    ready_s=server.get("ready_s"), first_success_s=server.get("first_success_s"),
                                    status=server["status"], loaded_nvml_bytes=server.get("loaded_resident_gpu_bytes"),
                                    settings=server.get("settings"), metadata=server.get("metadata")))
            for entry in server["points"]:
                key = _point_key(entry)
                source = directory / entry["directory"]
                try:
                    _require(not server_error, server_error)
                    repeats = _point(source, entry, engine, cases)
                    repeats.update(round=round_id, http_position=http_position)
                    if engine != "native":
                        plans[adapter, key, round_id].append(repeats)
                    elif key[0] == "W3":
                        native_plans[adapter, key, round_id].append(repeats)
                except (OSError, ValueError, TypeError, KeyError) as error:
                    repeats = {"round": round_id, "source": str(source), "error": str(error)}
                    try:
                        raw = _read(source / "point.json")
                        repeats["recorded_counts"] = {
                            key: raw.get(key) for key in ("status", "offered", "completed", "rejected", "failed",
                                                         "parity_failures")
                        }
                    except (OSError, ValueError):
                        pass
                records[adapter, engine, key].append(repeats)
    for key, matched in plans.items():
        hashes = {repeat["plan_sha256"] for repeat in matched}
        if len(hashes) > 1:
            for repeat in matched:
                repeat["error"] = "Unmatched HTTP case, item ID, or arrival plan in the same repeat"
        else:
            for repeat in native_plans[key]:
                if repeat["plan_sha256"] not in hashes:
                    repeat["error"] = "Direct FIFO W3 plan differs from matched HTTP offers"
    required = {(adapter, engine, key) for adapter in ADAPTER_ROWS for engine, key in _required(adapter)}
    sort_key = lambda item: (item[0], item[2][0], item[2][1], item[2][2] or 0, item[1])
    rows = [_aggregate(adapter, engine, key, records.get((adapter, engine, key), []), native_fifo_w3)
            for adapter, engine, key in sorted(required | optional | declared | records.keys(), key=sort_key)]
    highest_rates = {}
    for row in rows:
        if row["workload"] == "W3" and row["engine"] != "native":
            key = row["adapter"], row["engine"]
            previous = highest_rates.setdefault(key, None)
            if row.get("slo_met"):
                highest_rates[key] = max(previous or 0, row["offered_rate"])
    return {
        "target_revision": revision, "payload_form": cohort_payload_form, "sources": sources, "issues": issues,
        "excluded_servers": excluded, "startup": startup,
        "w3_highest_passing_rate": [dict(adapter=key[0], engine=key[1], rate=rate)
                                    for key, rate in sorted(highest_rates.items())],
        "cells": rows, "coverage_complete": not any(not issue.get("optional") for issue in issues) and all(
            row["status"] in ("complete", "n/a") for row in rows if not row["optional"]),
        "gap_candidates": _gap_candidates(rows),
    }


def _value(value):
    if value is None:
        return "—"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def markdown(report):
    header = f"Target runtime revision `{report['target_revision']}`."
    if report.get("payload_form"):
        header += f" Payload form: `{report['payload_form']}`."
    lines = [
        "# #51 cross-engine benchmark", "",
        header, "",
        "Three or more distinct 100-request parity-qualified repeats are required for complete cells.",
        "Native W3 uses direct FIFO offer-to-forecast timing. Its per-call execution time is in the JSON report.",
        "Historical datasets without direct FIFO W3 show N/A. W1 remains the unloaded model-only reference.",
        "W2/W5 use the largest admitted batch per model (TimesFM/Toto B16, Moirai B8).",
        "Toto W4/W5 are outside the mandatory matrix. Triton TorchScript is optional at B1/C2048/H96."
        " Moirai univariate attention is optional on Moirai.",
        "Warmed NVML is sampled after warmup and before timed requests. Peak NVML is sampled device residency.",
        "Ranges show repeat-to-repeat variation, not confidence intervals.",
        "W6 offers mixed sizes in bursts of 16 every 250 ms. It appears when a source run schedules it.", "",
    ]
    mixed = [cell for cell in report["cells"] if cell["workload"] == "W6"]
    for workload in ("W1", "W2", "W3", "W4", "W5", *(("W6",) if mixed else ())):
        lines += [f"## {workload}", "",
                  "| Model | Case / offer | Engine | Status | Done/offered | p50 / p95 / p99 ms | req/s (range) | series/s | Warm / peak NVML MiB | Peak allocated / reserved MiB | 500 ms SLO |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in (cell for cell in report["cells"] if cell["workload"] == workload):
            val = lambda metric: _value(row.get(metric))
            case = row["case"] if row["offered_rate"] is None else f"{row['offered_rate']} req/s"
            completed = f"{row['completed']}/{row['offered']}" if "completed" in row else "—"
            rate_range = row.get("repeat_ranges", {}).get("request_s")
            rate = f"{val('request_s')} ({_value(rate_range[0])}–{_value(rate_range[1])})" if rate_range else "—"
            slo = {None: "—", True: "pass", False: "fail"}[row.get("slo_met")]
            engine = f"{row['engine']} (optional)" if row["optional"] else row["engine"]
            lines.append(
                f"| {row['adapter']} | {case} | {engine} | {row['status']} | {completed} | "
                f"{val('p50_ms')} / {val('p95_ms')} / {val('p99_ms')} | {rate} | {val('series_s')} | "
                f"{val('warmed_nvml_mib')} / {val('peak_nvml_mib')} | "
                f"{val('peak_allocated_mib')} / {val('peak_reserved_mib')} | {slo} |"
            )
        lines.append("")
    if mixed:
        lines += ["## W6 by request size", "",
                  "Native rows time one model call at a time. HTTP rows time the scheduled offer through the reply.", "",
                  "| Model | Engine | Case | Done / offered | Requests/s | Series/s | p50 / p95 / p99 ms |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for row in mixed:
            for name, shape in row.get("by_case", {}).items():
                lines.append(f"| {row['adapter']} | {row['engine']} | {name} | {shape['completed']} / {shape['offered']} | "
                             f"{_value(shape['request_s'])} | {_value(shape['series_s'])} | "
                             + " / ".join(_value(shape.get(f"p{cut}_ms")) for cut in (50, 95, 99)) + " |")
        lines.append("")
    lines += ["## W3 highest tested passing offer", "",
              "All three repeats must fully complete at a p99 of 500 ms or less.", "",
              "| Model | Engine | Highest passing offer (req/s) |", "| --- | --- | --- |"]
    for row in report["w3_highest_passing_rate"]:
        lines.append(f"| {row['adapter']} | {row['engine']} | {_value(row['rate'])} |")
    lines += ["", "## Startup observations", "",
              "HTTP times are seconds from server launch. Native construction is one observation per reference.", "",
              "| Model | Engine | Round | Readiness s | First correct reply s | Native model construction s | Loaded NVML MiB |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in report["startup"]:
        loaded = row.get("loaded_nvml_bytes")
        values = [_value(row.get(field)) for field in
                  ("adapter", "engine", "round", "ready_s", "first_success_s", "model_construction_s")]
        lines.append("| " + " | ".join([*values, _value(loaded / MIB if _finite(loaded) else None)]) + " |")
    lines += ["", "## Candidate gaps for attribution", "",
              "A baseline must beat the best matched non-optional vTSFM mode by at least 10% in one metric. These candidates still need"
              " profiling and issue links. Comparison uses fully completed HTTP cells with identical repeat plans and"
              " at least three distinct launch positions per engine.", ""]
    for gap in report["gap_candidates"]:
        load = f", offer {gap['offered_rate']} req/s" if gap["offered_rate"] is not None else ""
        lines.append(f"- {gap['adapter']} {gap['case']}{load}. {gap['engine']} leads {gap['vtsfm']} by "
                     f"{gap['improvement_pct']:.1f}% on `{gap['metric']}`.")
    if not report["gap_candidates"]:
        lines.append("No eligible gaps in the supplied evidence.")
    lines += ["", "## Evidence gaps and failures", ""]
    for issue in report["issues"]:
        lines.append(f"- `{issue['source']}` — {issue['error']}")
    for row in report["cells"]:
        for repeat in row["repeats"]:
            if repeat.get("error"):
                lines.append(f"- `{repeat['source']}` — {repeat['error']}")
    lines += ["", "## Source runs", ""]
    for run in report["sources"]:
        packages = ", ".join(f"{name} {version}" for name, version in run["packages"].items())
        gpu = run["gpu"]
        payload = f" · payload `{run['payload_form']}`" if run.get("payload_form") else ""
        lines.append(f"- `{run['path']}` · {run['adapter']} · `{run['commit']}` · {gpu['name']} · driver "
                     f"{gpu['driver']} · {packages} · checkpoint `{run['checkpoint']}`{payload}.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+", help="Runner output directories that contain manifest.json")
    parser.add_argument("--revision", required=True, help="Exact runtime revision or its unique prefix")
    parser.add_argument("--json", type=Path, help="Write the structured report here")
    parser.add_argument("--markdown", type=Path, help="Write Markdown here, otherwise print it")
    args = parser.parse_args()
    report = summarize(args.roots, args.revision)
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    rendered = markdown(report)
    if args.markdown is None:
        print(rendered, end="")
    else:
        args.markdown.write_text(rendered)


if __name__ == "__main__":
    main()
