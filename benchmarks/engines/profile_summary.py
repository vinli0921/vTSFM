"""Summarize warmed diagnostic Nsight Systems SQLite traces for issue #51."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from benchmarks.nsight.analyze import base, cat, tables, union


NS_PER_MS = 1_000_000
PID_BITS = 24
PID_MASK = (1 << PID_BITS) - 1
GPU_TABLES = {
    "kernel": "CUPTI_ACTIVITY_KIND_KERNEL",
    "memcpy": "CUPTI_ACTIVITY_KIND_MEMCPY",
    "memset": "CUPTI_ACTIVITY_KIND_MEMSET",
}
HOST_TABLES = {
    "cuda_runtime": "CUPTI_ACTIVITY_KIND_RUNTIME",
    "cuda_driver": "CUPTI_ACTIVITY_KIND_DRIVER",
    "os_runtime": "OSRT_API",
}


def _columns(db, table):
    return {row[1] for row in db.execute(f"pragma table_info({table})")}


def _capture_window(db, available, requested):
    if requested is not None:
        start, stop = requested
        source = "explicit SQLite-relative window"
    else:
        needed = {"ANALYSIS_DETAILS", "TARGET_INFO_SESSION_START_TIME"}
        if not needed <= available:
            raise ValueError("Capture window metadata is unavailable. Supply a verified --window-ns START STOP.")
        analysis = list(db.execute("select startTime, stopTime, duration from ANALYSIS_DETAILS"))
        clocks = list(db.execute("select systemClockNs from TARGET_INFO_SESSION_START_TIME"))
        if len(analysis) != 1 or len(clocks) != 1:
            raise ValueError("Multiple or missing clocks/windows. Supply a verified --window-ns START STOP.")
        first, last, duration = analysis[0]
        origin = clocks[0][0]
        if origin is None or first is None or last is None or last - first != duration:
            raise ValueError("Capture bounds disagree with duration. Supply a verified --window-ns START STOP.")
        start, stop = first - origin, last - origin
        source = "Nsight capture bounds (ANALYSIS_DETAILS normalized to the session clock)"
    if not 0 <= start < stop:
        raise ValueError("Invalid capture window. Expected 0 <= START < STOP in SQLite-relative nanoseconds.")
    return start, stop, source


def _events(db, table, extra_columns, window):
    start, stop, _ = window
    fields = ", ".join(("start", "end", *extra_columns))
    query = f"select {fields} from {table} where end > start and end > ? and start < ?"
    for begin, end, *extra in db.execute(query, (start, stop)):
        yield max(begin, start), min(end, stop), extra


def _top_rollup(groups, limit):
    top = sorted(groups.items(), key=lambda item: (-item[1][0], item[0]))[:limit]
    return [{"name": name, "summed_elapsed_ms": elapsed / NS_PER_MS, "count": count}
            for name, (elapsed, count) in top]


def _add(groups, key, elapsed):
    counts = groups[key]
    counts[0] += elapsed
    counts[1] += 1


def _gpu(db, available, names, window, device, top):
    intervals = defaultdict(list)
    activity = {}
    kernel_names = defaultdict(lambda: [0, 0])
    observed_devices = set()
    for kind, table in GPU_TABLES.items():
        if table not in available:
            activity[kind] = {"table_present": False}
            continue
        fields = _columns(db, table)
        name_field = next((field for field in ("demangledName", "shortName", "nameId") if field in fields), "NULL")
        device_field = "deviceId" if "deviceId" in fields else "NULL"
        clipped = []
        for start, stop, (device_id, name_id) in _events(db, table, (device_field, name_field), window):
            observed_devices.add(device_id)
            if device is not None and device_id != device:
                continue
            intervals[device_id].append((start, stop))
            clipped.append((start, stop))
            if kind == "kernel":
                _add(kernel_names, names.get(name_id, str(name_id)) if name_id is not None else "(unresolved)", stop - start)
        activity[kind] = {
            "table_present": True,
            "count": len(clipped),
            "summed_elapsed_ms": sum(stop - start for start, stop in clipped) / NS_PER_MS,
            "union_ms": union(clipped) / NS_PER_MS,
        }
    if not any(row["table_present"] for row in activity.values()):
        raise ValueError("No CUDA GPU activity tables. Collect an Nsight trace with CUDA enabled.")
    if device is not None and device not in observed_devices:
        raise ValueError(f"No captured CUDA activities for SQLite deviceId {device} inside the window.")
    duration = window[1] - window[0]
    busy = union(interval for device_intervals in intervals.values() for interval in device_intervals)
    device_busy = {str(device_id): union(events) / duration for device_id, events in intervals.items()}
    return {
        "device": device,
        "any_device_active_ms": busy / NS_PER_MS,
        "any_device_active_fraction": busy / duration,
        "active_fraction_by_device": device_busy,
        "activity": activity,
        "top_kernels_by_summed_elapsed": _top_rollup(kernel_names, top),
    }


def _host(db, available, names, processes, window, pids, top):
    output = {}
    for group, table in HOST_TABLES.items():
        if table not in available:
            output[group] = {"table_present": False}
            continue
        by_name, by_category = (defaultdict(lambda: [0, 0]) for _ in range(2))
        by_thread, by_process = defaultdict(list), defaultdict(list)
        for start, stop, (name_id, global_tid) in _events(db, table, ("nameId", "globalTid"), window):
            if global_tid is None:
                if pids:
                    continue
                process = None
            else:
                process = global_tid & ~PID_MASK
                pid = (process >> PID_BITS) & PID_MASK
                if pids and pid not in pids:
                    continue
            name = base(names.get(name_id, f"StringIds:{name_id}"))
            by_thread[global_tid].append((start, stop))
            by_process[process].append((start, stop))
            _add(by_name, name, stop - start)
            if group != "os_runtime":
                _add(by_category, cat(name), stop - start)
        elapsed = sum(values[0] for values in by_name.values())
        output[group] = {
            "table_present": True,
            "count": sum(values[1] for values in by_name.values()),
            "summed_api_elapsed_ms": elapsed / NS_PER_MS,
            "thread_unioned_api_elapsed_ms": sum(union(events) for events in by_thread.values()) / NS_PER_MS,
            "wall_union_ms_any_thread_in_api": union(interval for events in by_thread.values() for interval in events) / NS_PER_MS,
            "top_api_by_summed_elapsed": _top_rollup(by_name, top),
            "by_category": _top_rollup(by_category, len(by_category)),
            "most_api_events_by_process": _top_processes(by_process, processes, top),
        }
    return output


def _top_processes(intervals, processes, top):
    rows = []
    for global_pid, events in sorted(intervals.items(), key=lambda item: -len(item[1]))[:top]:
        pid = (global_pid >> PID_BITS) & PID_MASK if global_pid is not None else None
        rows.append({
            "pid": pid,
            "name": processes.get(global_pid),
            "count": len(events),
            "summed_api_elapsed_ms": sum(stop - start for start, stop in events) / NS_PER_MS,
        })
    return rows


def summarize(path, *, window_ns=None, device=None, host_pids=(), completed=None, top=8):
    """Summarize the selected time window without changing the Nsight export.

    Overlapping GPU events count once toward active time. Host API time can
    include waits, and calls on different threads can overlap.
    """
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        available = tables(db)
        window = _capture_window(db, available, window_ns)
        names = dict(db.execute("select id, value from StringIds")) if "StringIds" in available else {}
        processes = dict(db.execute("select globalPid, name from PROCESSES")) if "PROCESSES" in available else {}
        gpu = _gpu(db, available, names, window, device, top)
        host = _host(db, available, names, processes, window, set(host_pids), top)
        config = defaultdict(list)
        if "META_DATA_CAPTURE" in available:
            for name, value in db.execute("select name, value from META_DATA_CAPTURE"):
                if name in ("CAPTURE_EVENT_TYPE", "CUDA_TRACE_SCOPE", "CUDA_SKIP_SOME_API_CALLS",
                            "OS_RUNTIME_OPTIONS:DURATION_THRESHOLD_NS"):
                    config[name].append(value)
    start, stop, source = window
    per_completion = None
    if completed:
        per_completion = {
            "gpu_active_wall_ms": gpu["any_device_active_ms"] / completed,
            "host_thread_unioned_api_ms": {
                group: item["thread_unioned_api_elapsed_ms"] / completed
                for group, item in host.items() if item["table_present"]
            },
        }
    return {
        "trace": str(path),
        "window": {"start_ns": start, "stop_ns": stop, "duration_ms": (stop - start) / NS_PER_MS, "basis": source},
        "capture_options": dict(config),
        "gpu": gpu,
        "host": host,
        "host_pid_filter": list(host_pids),
        "completed": completed,
        "elapsed_over_completed": per_completion,
        "limitations": [
            "CUDA activity coverage is a wall-time union of observed kernels, copies and sets. "
            "It does not measure SM occupancy or report activity missing from the trace.",
            "CUDA and OS-runtime events are wall intervals in recorded calls and may overlap or include blocked time. "
            "Summed and per-thread union totals can exceed capture wall time. Do not add runtime, driver and OS-runtime totals.",
            "CPU execution time is unavailable from these intervals. OS-runtime traces omit calls outside capture filters.",
            "The capture window can include idle gaps, warmups and control calls. Per-completion values amortize the traced "
            "elapsed totals over supplied completions and are not latency measurements.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+", help="SQLite exports from nsys export --type sqlite")
    parser.add_argument("--window-ns", type=int, nargs=2, metavar=("START", "STOP"), help="Override the capture bounds")
    parser.add_argument("--device", type=int, help="Restrict GPU activities to the reported CUDA deviceId")
    parser.add_argument("--host-pid", type=int, action="append", default=[], help="Restrict host APIs to a traced OS PID")
    parser.add_argument("--completed", type=int, help="Completed timed requests, if equal for all included traces")
    parser.add_argument("--top", type=int, default=8, help="Maximum number of top kernels, API calls, and processes")
    args = parser.parse_args()
    if args.top < 1 or (args.completed is not None and args.completed < 1):
        parser.error("--top and --completed must be positive")
    try:
        result = [summarize(trace, window_ns=args.window_ns, device=args.device,
                            host_pids=args.host_pid, completed=args.completed, top=args.top) for trace in args.traces]
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
