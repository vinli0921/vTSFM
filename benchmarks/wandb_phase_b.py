"""Collect phase B results (benchmarks/wandb_phase_b.sh) into W&B runs, one per measured point.

Same schema as the phase A engines upload: ``group`` = optimization, ``job_type`` = role of the arm
(baseline / optimized / a named control), config and metric names shared with phase A, and one
``<group>/summary`` run per group with a ratio table of optimized vs baseline per matched cell.

  python -m benchmarks.wandb_upload phase-b RESULTS_DIR --revision REV [--dry-run]
"""

import csv
import importlib.metadata
import json
from pathlib import Path
import re
import statistics
import subprocess

from benchmarks.wandb_upload import POINT_METRICS, delta, log_summary, mib, parity_tag

MEASURE_METRICS = ('request_per_s', 'series_per_s', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'elapsed_wall_s',
                   'completed', 'failed', 'cancelled', 'rejected', 'warmed_resident_gpu_bytes',
                   'peak_resident_gpu_bytes')

# group -> {arm: job_type}; arms not listed keep their own name as job_type.
ROLES = {
    'cuda-graph-replay': {'dense-eager': 'baseline', 'dense-graph': 'optimized'},
    'whole-fusion': {'1-slot': 'baseline', '4-slot': 'optimized'},
    'toto-unit-scaling': {'upstream-scaling': 'baseline', 'fast-scaling': 'optimized',
                          'stride-aware-scaling': 'optimized'},
    'compile': {'eager': 'baseline', 'compile': 'optimized'},
    'precision': {'fp32': 'baseline'},
    'moirai-fused-attention': {'unpatched': 'baseline', 'patched': 'optimized'},
    'continuous-batching': {'whole': 'baseline', 'continuous': 'optimized'},
    'timesfm-flip-decode': {'split-native-assembly': 'baseline', 'packed-vector-assembly': 'optimized'},
    'anomaly-calibration': {'serial': 'baseline', 'batched': 'optimized'},
}
# group -> [(baseline arm, optimized arm)] for the summary ratio table.
PAIRS = {
    'cuda-graph-replay': [('dense-eager', 'dense-graph'), ('paged-eager', 'paged-graph')],
    'whole-fusion': [('1-slot', '4-slot')],
    'toto-unit-scaling': [('upstream-scaling', 'fast-scaling'), ('upstream-scaling', 'stride-aware-scaling'),
                          ('upstream-scaling', 'native-layout-scaling')],
    'compile': [('eager', 'compile')],
    'precision': [('fp32', 'tf32'), ('fp32', 'bf16')],
    'moirai-fused-attention': [('unpatched', 'patched')],
    'continuous-batching': [('whole', 'continuous')],
    'timesfm-flip-decode': [('split-native-assembly', 'packed-vector-assembly'),
                            ('split-native-assembly', 'split-vector-assembly'),
                            ('packed-native-assembly', 'packed-vector-assembly')],
    'anomaly-calibration': [('serial', 'batched')],
}


def _json(path):
    return json.loads(Path(path).read_bytes())


def _p99(samples):
    values = sorted(s['latency_s'] * 1e3 if isinstance(s, dict) else s * 1e3 for s in samples or []
                    if (s.get('latency_s') if isinstance(s, dict) else s) is not None
                    and (not isinstance(s, dict) or s.get('status', 'passed') in ('passed', 'ok', None)))
    if not values:
        return None
    return values[min(len(values) - 1, int(round(0.99 * (len(values) - 1))))]


def _measure(m):
    """measure_requests-style dict -> phase A metric names (adds p99_ms from samples when present)."""
    out = {k: m[k] for k in MEASURE_METRICS if m.get(k) is not None}
    if 'p99_ms' not in out and (p99 := _p99(m.get('samples'))) is not None:
        out['p99_ms'] = p99
    return out


def _geometry(text):
    found = {k: int(v) for k, v in re.findall(r'(?:^|[-_])([bch])(\d+)', text or '')}
    keys = {'b': 'batch_rows', 'c': 'context', 'h': 'horizon'}
    return {keys[k]: v for k, v in found.items()}


def _max_error(entries):
    values = [e.get('max_abs_error') for e in entries if isinstance(e, dict) and e.get('max_abs_error') is not None]
    return max(values) if values else None


def _parity_ok(entries):
    """Harness parity records -> True/False, or None when nothing was checked.

    compare_response() raises on a miss, so a record without a status passed. Recording
    harnesses (VTSFM_PERF_PARITY=record, the compile gate) mark misses with a status.
    """
    records = [e for e in entries if isinstance(e, dict)]
    if not records:
        return None
    return all(e.get('status', 'passed') == 'passed' for e in records)


def _point(group, adapter, arm, shape, rep, metrics, *, clients=None, rate=None, workload=None, config=None,
           max_abs_error=None, parity_ok=None, tags=(), source=None):
    return dict(group=group, adapter=adapter, arm=arm, shape=shape, rep=rep, clients=clients, rate=rate,
                workload=workload or shape, metrics=metrics, config=config or {}, max_abs_error=max_abs_error,
                parity_ok=parity_ok, tags=list(tags), source=str(source) if source else None)


def cuda_graph_replay(root):
    for path in sorted((root / 'cuda-graph-replay').glob('repetition-*-*/point.json')):
        p = _json(path)
        metrics = _measure(p.get('measurement') or {})
        for key in ('cold_observed_http_s', 'startup_ready_s'):
            if p.get(key) is not None:
                metrics[key] = p[key]
        memory = p.get('worker_memory_after_trials') or {}
        for key in ('peak_allocated_bytes', 'peak_reserved_bytes'):
            if memory.get(key) is not None:
                metrics[key] = memory[key]
        yield _point('cuda-graph-replay', 'timesfm25', p['mode'], f"b{p['rows']}-c{p['context']}-h{p['horizon']}",
                     p['repetition'], metrics, clients=p.get('clients', 1),
                     config=dict(batch_rows=p['rows'], context=p['context'], horizon=p['horizon'],
                                 requests=p.get('requests'), warmups=p.get('warmups'), status=p.get('status'),
                                 execution='cuda-graph' if 'graph' in p['mode'] else 'eager',
                                 attention=p['mode'].split('-')[0], harness='benchmarks.timesfm_graph_http',
                                 graph_replays=(p.get('route_delta_trials') or {}).get('graph_replays')),
                     max_abs_error=_max_error(p.get('parity') or []), parity_ok=_parity_ok(p.get('parity') or []),
                     source=path)


def whole_fusion(root, revision):
    from benchmarks.engines.report import summarize

    for run_dir in sorted((root / 'whole-fusion').glob('*-slots*')):
        slots = int(run_dir.name.rsplit('slots', 1)[1])
        report = summarize([run_dir], revision)
        for cell in report['cells']:
            if cell['engine'] != 'vtsfm-whole':
                continue
            for repeat in cell['repeats']:
                if 'error' in repeat:
                    continue
                metrics = {('request_per_s' if k == 'request_s' else k): repeat[k]
                           for k in POINT_METRICS if repeat.get(k) is not None}
                yield _point('whole-fusion', cell['adapter'], f'{slots}-slot', f"{cell['workload']}-{cell['case']}",
                             repeat['round'], metrics, rate=cell['offered_rate'], workload=cell['workload'],
                             config=dict(slots=slots, boundary=cell['boundary'], requests=repeat.get('offered'),
                                         harness='benchmarks.engines.run', **_geometry(cell['case'])),
                             max_abs_error=repeat.get('max_abs_error'),
                             # summarize() drops any repeat whose requests missed the parity gate.
                             parity_ok=True if repeat.get('max_abs_error') is not None else None,
                             source=repeat.get('source'))
    # TimesFM offered-arrival scenarios: single (1 slot) vs whole (4 slots) from the continuous harness.
    for point in continuous_batching(root, modes=('single', 'whole')):
        point.update(group='whole-fusion', arm={'single': '1-slot', 'whole': '4-slot'}[point['arm']])
        point['tags'].append('from-continuous-harness')
        yield point


def toto_unit_scaling(root):
    names = {'0': 'upstream-scaling', '1': 'fast-scaling', 'stride-aware': 'stride-aware-scaling',
             'native-layout': 'native-layout-scaling'}
    for run_dir in sorted((root / 'toto-unit-scaling').glob('block*-scaling*')):
        if not (run_dir / 'run.json').exists():
            continue
        run = _json(run_dir / 'run.json')
        block = int(re.search(r'block(\d+)', run_dir.name)[1])
        arm = names.get(run.get('arithmetic'), f"scaling-{run.get('arithmetic')}")
        for point in run.get('points', []):
            for timing in point.get('timings', []):
                raw = run_dir / Path(timing['raw']).name if timing.get('raw') else None
                metrics = _measure(_json(raw)) if raw and raw.exists() else {}
                metrics.update({k: timing[k] for k in ('request_per_s', 'p50_ms', 'p95_ms', 'peak_resident_gpu_bytes')
                                if timing.get(k) is not None})
                if point.get('first_request_s') is not None:
                    metrics['first_request_s'] = point['first_request_s']
                checks = [point.get('parity'), timing.get('post_parity')]
                error = _max_error(checks)
                yield _point('toto-unit-scaling', 'toto2', arm, point['case'], block, metrics,
                             clients=timing['clients'],
                             config=dict(unit_scaling=run.get('arithmetic'), status=run.get('status'),
                                         start_to_ready_s=run.get('start_to_ready_s'),
                                         harness='benchmarks.toto_compile', **_geometry(point['case'])),
                             max_abs_error=error, parity_ok=_parity_ok(checks), source=raw or run_dir)


def _test_models(root, group, label_of):
    """scripts/test-models.sh --profile performance outputs: <group>/<adapter>-<label>/<adapter>/performance.json."""
    for run_dir in sorted((root / group).glob('*-*')):
        match = re.fullmatch(r'(?P<adapter>[a-z0-9]+)-(?P<label>[a-z0-9]+)(?:-r(?P<rep>\d+))?', run_dir.name)
        if not match:
            continue
        adapter, label, rep = match['adapter'], match['label'], int(match['rep'] or 1)
        path = run_dir / adapter / 'performance.json'
        if not path.exists():
            continue
        doc = _json(path)
        for index, p in enumerate(doc.get('points', [])):
            if p.get('request_per_s') is None:
                continue
            execution = p.get('forecast_execution') or doc.get('forecast_execution')
            if isinstance(execution, dict):
                execution = execution.get(p.get('backend'))
            if p.get('backend') == 'vtsfm':
                arm, point_rep = label_of(label), rep
            elif group == 'compile':  # the native backend is always eager: one arm, two runs per round
                arm, point_rep = 'native', f"{rep}{label[0]}"
            else:  # precision overrides (TF32) also reach the native process
                arm, point_rep = f'native-{label}', rep
            yield _point(group, adapter, arm, p['case'], point_rep, _measure(p), clients=p.get('clients'),
                         config=dict(backend=p.get('backend'), status=p.get('status'),
                                     execution=execution,
                                     precision=doc.get('precision') or (label if group == 'precision' else 'fp32'),
                                     payload=p.get('payload_form'), requests=p.get('requests'), warmups=p.get('warmups'),
                                     harness='scripts/test-models.sh --profile performance', **_geometry(p['case'])),
                         max_abs_error=_max_error(p.get('parity') or []), parity_ok=_parity_ok(p.get('parity') or []),
                         source=path)


def compile_group(root):
    yield from _test_models(root, 'compile', lambda label: label)


def precision(root):
    yield from _test_models(root, 'precision', lambda label: label)


def moirai_fused_attention(root):
    base = root / 'moirai-fused-attention'
    rows = []
    if (base / 'grid' / 'grid.csv').exists():
        with open(base / 'grid' / 'grid.csv') as handle:
            rows = list(csv.DictReader(handle))
    elif (base / 'points.jsonl').exists():
        rows = [json.loads(line) for line in (base / 'points.jsonl').read_text().splitlines() if line.startswith('{')]
    for row in rows:
        number = lambda k: float(row[k]) if row.get(k) not in (None, '') else None  # noqa: E731
        metrics = {k: number(k) for k in ('p50_ms', 'min_ms', 'series_per_s', 'peak_alloc_mib',
                                          'peak_alloc_above_weights_mib', 'peak_reserved_mib', 'reps')
                   if number(k) is not None}
        b, c, h = (int(row[k]) for k in ('batch', 'context', 'horizon'))
        yield _point('moirai-fused-attention', 'moirai2', row['arm'], f'b{b}-c{c}-h{h}', 1, metrics,
                     config=dict(batch_rows=b, context=c, horizon=h, status=row.get('status'), error=row.get('error'),
                                 boundary='direct model call', harness='benchmarks.moirai_attention'),
                     tags=[] if row.get('status') == 'ok' else [row.get('status') or 'error'],
                     source=base)


def continuous_batching(root, modes=('whole', 'continuous')):
    for run_dir in sorted((root / 'continuous-batching').glob('round*')):
        rep = int(re.search(r'round(\d+)', run_dir.name)[1])
        for path in sorted(run_dir.glob('*/*.json')):
            mode, scenario = path.parent.name, path.stem
            if mode not in modes or scenario.startswith(('expected', 'warmup')):
                continue
            result = _json(path)
            metrics = _measure(result)
            for key in ('offered_sojourn_p95_ms', 'dispatch_lag_p95_ms', 'rejection_rate'):
                if result.get(key) is not None:
                    metrics[key] = result[key]
            yield _point('continuous-batching', 'timesfm25', mode, scenario, rep, metrics, workload=scenario,
                         config=dict(slots=1 if mode == 'single' else 4, forecast_mode='block' if mode == 'continuous'
                                     else 'whole', requests=result.get('offered'), harness='benchmarks.continuous'),
                         parity_ok=True, tags=['parity-asserted'], source=path)


def timesfm_flip_decode(root):
    path = root / 'timesfm-flip-decode' / 'flip.json'
    if not path.exists():
        return
    doc = _json(path)
    b, c, h = doc.get('geometry') or (None, None, None)
    for arm, result in (doc.get('arms') or {}).items():
        parity = result.get('parity') or {}
        metrics = {k: result[k] for k in ('direct_p50_ms',) if result.get(k) is not None}
        if metrics.get('direct_p50_ms'):
            metrics['p50_ms'] = metrics['direct_p50_ms']
            metrics['series_per_s'] = b / (metrics['direct_p50_ms'] / 1e3) if b else None
        metrics.update({f'parity_{k}': parity[k] for k in ('misses', 'values', 'max_tolerance_multiple') if k in parity})
        yield _point('timesfm-flip-decode', 'timesfm25', arm, f'b{b}-c{c}-h{h}', 1,
                     {k: v for k, v in metrics.items() if v is not None},
                     config=dict(batch_rows=b, context=c, horizon=h, case=doc.get('case'), boundary='direct runtime call',
                                 harness='benchmarks.timesfm_flip_ablation', parity_status=parity.get('status')),
                     max_abs_error=parity.get('max_abs_error'),
                     parity_ok=None if 'status' not in parity else parity['status'] == 'passed', source=path)


def anomaly_calibration(root):
    base = root / 'anomaly-calibration'
    parity = _json(base / 'parity.json') if (base / 'parity.json').exists() else {}
    for arm in ('serial', 'batched'):
        path = base / f'{arm}.json'
        if not path.exists():
            continue
        r = _json(path)
        metrics = {k: r[k] for k in ('wall_s', 'n_anomalies', 'peak_nvml_mib', 'peak_allocated_mib', 'peak_reserved_mib')
                   if r.get(k) is not None}
        tags = [] if arm == 'serial' else [f"labels-{'equal' if parity.get('labels_equal') else 'differ'}"]
        yield _point('anomaly-calibration', 'toto2', arm, f"chiller6-c{r['train']}-h{r['holdout']}", 1, metrics,
                     workload='chiller6-recipe',
                     config=dict(batch_rows=r.get('batch_size'), context=r['train'], horizon=r['holdout'],
                                 coverage=r.get('coverage'), seed=r.get('seed'), model=r.get('model'),
                                 checkpoint=r.get('checkpoint'), values_match_doc=r.get('values_match_doc'),
                                 allocator_fraction=r.get('allocator_fraction'), assetops_commit=r.get('assetops_commit'),
                                 boundary='run_recipe entry to CUDA completion incl. model load',
                                 harness='benchmarks.wandb_calibration', status=r.get('status')),
                     # the serial arm is the reference; the batched arm carries the residual/interval parity
                     max_abs_error=None if arm == 'serial' else parity.get('max_abs_error'),
                     # compare() decides on labels, NaN masks and its own 1e-5 tolerance.
                     parity_ok=None if arm == 'serial' or 'parity' not in parity else parity['parity'] == 'pass',
                     tags=tags + (['reference'] if arm == 'serial' else []), source=path)


def collect(root, revision):
    root = Path(root)
    loaders = [cuda_graph_replay, lambda r: whole_fusion(r, revision), toto_unit_scaling, compile_group, precision,
               moirai_fused_attention, continuous_batching, timesfm_flip_decode, anomaly_calibration]
    points = []
    for loader in loaders:
        points.extend(loader(root))
    return points


def _environment():
    env = {}
    for package in ('torch', 'vllm'):
        try:
            env[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            env[package] = None
    try:
        name, driver = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                                               text=True).splitlines()[0].split(', ')
        env.update(gpu=name, driver=driver)
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        pass
    return env


def run_name(p):
    name = f"{p['group']}/{p['adapter']}/{p['arm']}/{p['shape']}"
    if p['clients']:
        name += f"-k{p['clients']}"
    if p['rate']:
        name += f"-r{p['rate']:g}"
    return name + f"-rep{p['rep']}"


def upload(args, init):
    """``init`` is wandb_upload._init (prints in dry-run, returns None)."""
    points = collect(args.root, args.revision)
    environment = _environment()
    names, skipped = set(), []
    for p in points:
        name = run_name(p)
        if name in names:
            skipped.append({'name': name, 'error': 'duplicate run name'})
            continue
        names.add(name)
        job_type = ROLES.get(p['group'], {}).get(p['arm'], p['arm'])
        config = {'adapter': p['adapter'], 'backend': p['config'].pop('backend', 'vtsfm'), 'arm': p['arm'],
                  'clients': p['clients'], 'offered_rps': p['rate'], 'workload': p['workload'], 'repeat': p['rep'],
                  'precision': 'fp32', 'execution': 'eager', 'commit': args.revision, 'source': p['source'],
                  **environment, **{k: v for k, v in p['config'].items() if v is not None}}
        tags = [p['group'], p['adapter'], job_type, 'main', 'phase-b', parity_tag(p['parity_ok']), *p['tags']]
        metrics = dict(p['metrics'])
        if p['max_abs_error'] is not None:
            metrics['max_abs_error'] = p['max_abs_error']
        run = init(args, group=p['group'], job_type=job_type, name=name, tags=tags, config=config,
                   notes=f"{p['group']}: {p['arm']} on {p['adapter']} {p['shape']}")
        if run is not None:
            run.log(metrics)
            run.summary.update(metrics)
            run.finish()
    summaries = upload_summaries(args, init, points)
    return {'uploaded': len(names), 'skipped': skipped, 'summaries': summaries,
            'by_group': {g: sum(p['group'] == g for p in points) for g in dict.fromkeys(p['group'] for p in points)}}


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def upload_summaries(args, init, points):
    columns = ['adapter', 'workload', 'shape', 'clients', 'offered_rps', 'baseline_arm', 'optimized_arm',
               'baseline_req_s', 'optimized_req_s', 'speedup', 'baseline_p50_ms', 'optimized_p50_ms',
               'baseline_p99_ms', 'optimized_p99_ms', 'peak_mem_delta_mib', 'repeats']
    cells = {}
    for p in points:
        cells.setdefault((p['group'], p['adapter'], p['shape'], p['clients'], p['rate'], p['arm']), []).append(p)
    out = {}
    for group, pairs in PAIRS.items():
        rows = []
        for base_arm, opt_arm in pairs:
            for (g, adapter, shape, clients, rate, arm), opts in cells.items():
                if g != group or arm != opt_arm:
                    continue
                bases = cells.get((group, adapter, shape, clients, rate, base_arm))
                if not bases:
                    continue
                med = lambda ps, k: _median([q['metrics'].get(k) for q in ps])  # noqa: E731
                throughput = 'request_per_s' if med(opts, 'request_per_s') else 'series_per_s'
                b_tp, o_tp = med(bases, throughput), med(opts, throughput)
                b50, o50 = med(bases, 'p50_ms'), med(opts, 'p50_ms')
                speedup = o_tp / b_tp if b_tp and o_tp else (b50 / o50 if b50 and o50 else None)
                if speedup is None and med(bases, 'wall_s') and med(opts, 'wall_s'):
                    speedup = med(bases, 'wall_s') / med(opts, 'wall_s')  # whole-recipe wall time
                if speedup is None:
                    continue
                # None unless both arms recorded the same kind of memory telemetry.
                memory = None
                for key in ('peak_resident_gpu_bytes', 'peak_nvml_mib', 'peak_alloc_mib'):
                    b_mem, o_mem = med(bases, key), med(opts, key)
                    if b_mem is not None or o_mem is not None:
                        memory = delta(mib({key: o_mem}) if o_mem is not None else None,
                                       mib({key: b_mem}) if b_mem is not None else None)
                        break
                rows.append([adapter, opts[0]['workload'], shape, clients, rate, base_arm, opt_arm, b_tp, o_tp, speedup,
                             b50, o50, med(bases, 'p99_ms'), med(opts, 'p99_ms'), memory, min(len(bases), len(opts))])
        if not rows:
            continue
        out[group] = len(rows)
        run = init(args, group=group, job_type='summary', name=f'{group}/summary', tags=[group, 'summary', 'phase-b'],
                   config={'pairs': [f'{b}->{o}' for b, o in pairs], 'revision': args.revision})
        if run is None:
            print(json.dumps({'summary': group, 'rows': rows}, default=str))
            continue
        log_summary(run, columns, rows, [r[9] for r in rows])
    return out
