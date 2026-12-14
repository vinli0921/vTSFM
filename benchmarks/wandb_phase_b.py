"""Collect phase B results (benchmarks/wandb_phase_b.sh) into W&B runs, one per measured point.

Same schema as the phase A engines upload: ``group`` = optimization, ``job_type`` = role of the arm
(baseline / optimized / a named control), config and metric names shared with phase A, and one
``<group>/summary`` run per group with a ratio table of optimized vs baseline per matched cell.

  python -m benchmarks.wandb_upload [--dry-run] phase-b RESULTS_DIR --revision REV
"""

import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

from benchmarks.common import percentile
from benchmarks.engines.report import MIN_REQUESTS
from benchmarks.wandb_upload import POINT_METRICS, delta, log_summary, mib, parity_tag

MEASURE_METRICS = ('request_per_s', 'series_per_s', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'elapsed_wall_s',
                   'completed', 'failed', 'cancelled', 'rejected', 'warmed_resident_gpu_bytes',
                   'peak_resident_gpu_bytes')

# group -> {arm: job_type}; arms not listed keep their own name as job_type.
ROLES = {
    'cuda-graph-replay': {'dense-eager': 'baseline', 'dense-graph': 'optimized',
                          'paged-eager': 'baseline', 'paged-graph': 'optimized',
                          'eager': 'baseline', 'graph': 'optimized'},
    'whole-fusion': {'1-slot': 'baseline', '4-slot': 'optimized'},
    'toto-unit-scaling': {'upstream-scaling': 'baseline', 'fast-scaling': 'optimized',
                          'stride-aware-scaling': 'optimized'},
    'compile': {'eager': 'baseline', 'compile': 'optimized'},
    'precision': {'fp32': 'baseline'},
    'moirai-fused-attention': {'unpatched': 'baseline', 'patched': 'optimized'},
    'continuous-batching': {'whole': 'baseline', 'continuous': 'optimized'},
    'timesfm-flip-decode': {'split-native-assembly': 'baseline', 'packed-vector-assembly': 'optimized',
                            'split-linear-vector-assembly': 'optimized'},
    'anomaly-calibration': {'serial': 'baseline', 'batched': 'optimized'},
}
# group -> [(baseline arm, optimized arm)] for the summary ratio table.
PAIRS = {
    'cuda-graph-replay': [('dense-eager', 'dense-graph'), ('paged-eager', 'paged-graph'), ('eager', 'graph')],
    'whole-fusion': [('1-slot', '4-slot')],
    'toto-unit-scaling': [('upstream-scaling', 'fast-scaling'), ('upstream-scaling', 'stride-aware-scaling'),
                          ('upstream-scaling', 'native-layout-scaling')],
    'compile': [('eager', 'compile')],
    'precision': [('fp32', 'tf32'), ('fp32', 'bf16')],
    'moirai-fused-attention': [('unpatched', 'patched')],
    'continuous-batching': [('whole', 'continuous')],
    'timesfm-flip-decode': [('split-native-assembly', 'packed-vector-assembly'),
                            ('split-native-assembly', 'split-linear-vector-assembly'),
                            ('split-native-assembly', 'split-vector-assembly'),
                            ('split-linear-native-assembly', 'split-linear-vector-assembly'),
                            ('packed-native-assembly', 'packed-vector-assembly')],
    'anomaly-calibration': [('serial', 'batched')],
}


def _json(path):
    return json.loads(Path(path).read_bytes())


def _optional(path):
    return _json(path) if path.is_file() else {}


def _environment(record):
    """Read the measurement host's metadata. The upload host can differ."""
    gpu = record.get('gpu') or {}
    if isinstance(gpu, str):
        gpu = {'name': gpu}
    packages = record.get('packages') or {}
    info = dict(gpu=gpu.get('name'), driver=gpu.get('driver'), model=record.get('model_id') or record.get('model'),
                checkpoint=record.get('model_revision') or record.get('checkpoint'),
                commit=record.get('commit') or record.get('source_commit') or record.get('git_revision'))
    for name in ('torch', 'vllm'):
        value = packages.get(name) or record.get(name)
        info[name] = value.get('version') if isinstance(value, dict) else value
    return {k: v for k, v in info.items() if v is not None}


def _p99(samples):
    values = [s['latency_s'] * 1e3 if isinstance(s, dict) else s * 1e3 for s in samples or []
              if (s.get('latency_s') if isinstance(s, dict) else s) is not None
              and (not isinstance(s, dict) or s.get('status', 'passed') in ('passed', 'ok', None))]
    return percentile(values, .99) if values else None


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
    return all(e.get('status', 'passed') in ('passed', 'ok') and e.get('qualified', True) for e in records)


def _point(group, adapter, arm, shape, rep, metrics, *, clients=None, rate=None, workload=None, config=None,
           max_abs_error=None, parity_ok=None, tags=(), source=None):
    config = config or {}
    requests = config.get('requests')
    if config.get('smoke_only') or (requests is not None and requests < MIN_REQUESTS):
        config['smoke_only'] = True
        tags = [*tags, 'smoke']
    return dict(group=group, adapter=adapter, arm=arm, shape=shape, rep=rep, clients=clients, rate=rate,
                workload=workload or shape, metrics=metrics, config=config, max_abs_error=max_abs_error,
                parity_ok=parity_ok, tags=list(tags), source=str(source) if source else None)


def cuda_graph_replay(root):
    harnesses = [('cuda-graph-replay', 'timesfm25', 'benchmarks.timesfm_graph_http'),
                 ('timesfm-chiller-graph', 'timesfm25', 'benchmarks.timesfm_chiller_graph_http'),
                 ('toto-graph', 'toto2', 'benchmarks.toto_graph_http')]
    for directory, adapter, harness in harnesses:
        base = root / directory
        manifest = _optional(base / 'manifest.json')
        environment = _environment(manifest)
        if directory == 'timesfm-chiller-graph':
            native = _optional(base / 'native-reference.json')
            if native:
                environment.update(model=native['model_id'], checkpoint=native['model_revision'])
            environment['native_archive_sha256'] = (manifest.get('provenance') or {}).get('archived_native_sha256')
        for path in sorted(base.glob('repetition-*-*/point.json')):
            p = _json(path)
            config = environment.copy()
            config.update(harness=harness, status=p.get('status'), run_status=manifest.get('status'),
                          execution='cuda-graph' if p['mode'].endswith('graph') else 'eager',
                          slots=1, parity_reference='native-fp32')
            worker = p.get('worker_config') or {}
            if worker.get('torch_version'):
                config['torch'] = worker['torch_version']
            if directory == 'cuda-graph-replay':
                shape = p['rows'], p['context'], p['horizon']
                checks = p.get('parity') or []
                config['attention'] = p['mode'].split('-')[0]
                arms = {str(p.get('clients', 1)): p}
            else:
                shape = p['geometry']
                checks = list(p['parity'].values())
                arms = p.get('measurements', {})
                config['case'] = (manifest.get('provenance') or {}).get('case')
                if adapter == 'toto2':
                    config['toto_unit_scaling_mode'] = (p.get('worker_environment') or {}).get(
                        'VTSFM_TOTO_FAST_UNIT_SCALING')
                else:
                    config['timesfm_flip_layout'] = {
                        'packed-eager': 'packed', 'split-linear-eager': 'split-linear',
                        'dense-eager': 'split', 'dense-graph': 'split',
                    }[p['mode']]
            rows, context, horizon = shape
            config.update(batch_rows=rows, context=context, horizon=horizon)
            parity = p.get('native_parity_qualified', _parity_ok(checks))
            for clients, arm in arms.items():
                measured = arm.get('measurement')
                if not measured:
                    continue
                metrics = _measure(measured)
                if 'p99_ms' not in metrics:
                    raw = _optional(path.parent / f'requests-c{clients}.json')
                    if (p99 := _p99(raw.get('samples'))) is not None:
                        metrics['p99_ms'] = p99
                _graph_metrics(metrics, p, arm)
                yield _point('cuda-graph-replay', adapter, p['mode'], f'b{rows}-c{context}-h{horizon}',
                             p['repetition'], metrics, clients=int(clients),
                             config=dict(config, requests=measured.get('requests', p.get('requests')),
                                         warmups=measured.get('warmups', p.get('warmups')),
                                         measurement_status=measured.get('status')),
                             max_abs_error=_max_error(checks), parity_ok=parity, source=path)


def _graph_metrics(metrics, point, arm):
    for key in ('cold_observed_http_s', 'startup_ready_s'):
        if point.get(key) is not None:
            metrics[key] = point[key]
    memory = arm.get('worker_memory_after_timing') or point.get('worker_memory_after_trials') or {}
    for key in ('peak_allocated_bytes', 'peak_reserved_bytes'):
        if memory.get(key) is not None:
            metrics[key] = memory[key]
    ready = point.get('route_at_readiness') or point.get('routes', {}).get('ready') or {}
    setup = ready.get('setup') or {}
    for key in ('seconds', 'capture_seconds', 'construction_seconds', 'allocated_delta_bytes', 'reserved_delta_bytes'):
        if setup.get(key) is not None:
            metrics[f'setup_{key}'] = setup[key]
    # The Chiller harnesses take one counter snapshot before both warmup and timing.
    for field, suffix in (('route_delta_trials', ''), ('route_delta_warmup_and_timed', '_including_warmups')):
        for key in ('graph_replays', 'fallbacks'):
            if (value := (arm.get(field) or {}).get(key)) is not None:
                metrics[key + suffix] = value


def whole_fusion(root, revision):
    from benchmarks.engines.report import summarize
    from benchmarks.wandb_upload import _workload_shapes

    for run_dir in sorted((root / 'whole-fusion').glob('*-slots*')):
        slots = int(run_dir.name.rsplit('slots', 1)[1])
        report = summarize([run_dir], revision)
        if report['issues'] or not report['sources']:
            raise ValueError(f"Unqualified engine run in {run_dir}: {report['issues']}")
        source, = report['sources']
        shapes = _workload_shapes(source)
        settings = {s['round']: s['settings'] for s in report['startup'] if s['engine'] == 'vtsfm-whole'}
        for cell in report['cells']:
            if cell['engine'] != 'vtsfm-whole':
                continue
            for repeat in cell['repeats']:
                if 'error' in repeat:
                    raise ValueError(f"Unqualified repeat in {run_dir}: {repeat['error']}")
                runtime = settings.get(repeat['round']) or {}
                if runtime.get('max_active_slots', slots) != slots:
                    raise ValueError(f'Wrong slot count in {run_dir}')
                metric_names = {'request_s': 'request_per_s', 'series_s': 'series_per_s'}
                metrics = {metric_names.get(k, k): repeat[k] for k in POINT_METRICS if repeat.get(k) is not None}
                yield _point('whole-fusion', cell['adapter'], f'{slots}-slot', f"{cell['workload']}-{cell['case']}",
                             repeat['round'], metrics, rate=cell['offered_rate'], workload=cell['workload'],
                             config=dict(_environment(source), slots=slots, boundary=cell['boundary'],
                                         requests=repeat.get('offered'), payload=source.get('payload_form', 'json'),
                                         smoke_only=cell['status'] == 'partial', plan_sha256=repeat.get('plan_sha256'),
                                         forecast_batch_rows=runtime.get('forecast_batch_rows'),
                                         attention=runtime.get('attention'), parity_reference='native-fp32',
                                         harness='benchmarks.engines.run', **shapes.get(cell['case'], {})),
                             max_abs_error=repeat.get('max_abs_error'),
                             # summarize() drops any repeat whose requests missed the parity gate.
                             parity_ok=True if repeat.get('max_abs_error') is not None else None,
                             source=repeat.get('source'))
    # The offered-arrival harness also compares single (1 slot) and whole (4 slots).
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
        config = _environment(run)
        config['torch'] = run.get('worker_config', {}).get('torch_version')
        block = int(re.search(r'block(\d+)', run_dir.name)[1])
        arm = names.get(run.get('arithmetic'), f"scaling-{run.get('arithmetic')}")
        for point in run.get('points', []):
            for timing in point.get('timings', []):
                raw = run_dir / Path(timing['raw']).name if timing.get('raw') else None
                measured = _json(raw) if raw else {}
                metrics = _measure(measured)
                metrics.update({k: timing[k] for k in ('request_per_s', 'p50_ms', 'p95_ms', 'peak_resident_gpu_bytes')
                                if timing.get(k) is not None})
                if point.get('first_request_s') is not None:
                    metrics['first_request_s'] = point['first_request_s']
                checks = [point.get('parity'), timing.get('post_parity')]
                error = _max_error(checks)
                yield _point('toto-unit-scaling', 'toto2', arm, point['case'], block, metrics,
                             clients=timing['clients'],
                             config=dict(config, commit=run.get('revision'), status=run.get('status'),
                                         requests=measured.get('requests'), warmups=measured.get('warmups'),
                                         measurement_status=measured.get('status'), unit_scaling=run.get('arithmetic'),
                                         toto_unit_scaling_mode=run.get('actual_scope', {}).get('unit_scaling_mode'),
                                         parity_reference='native-fp32',
                                         start_to_ready_s=run.get('start_to_ready_s'),
                                         harness='benchmarks.toto_compile', **_geometry(point['case'])),
                             max_abs_error=error, parity_ok=_parity_ok(checks), source=raw or run_dir)


def _test_models(root, group):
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
        run = _optional(path.with_name('run.json'))
        config = _environment(run)
        if doc.get('source_commit'):
            if run.get('commit') and run['commit'] != doc['source_commit']:
                raise ValueError(f'Inconsistent source revision in {path}')
            config['commit'] = doc['source_commit']
        precision = doc.get('precision') or run.get('precision') or (label if group == 'precision' else 'fp32')
        for p in doc.get('points', []):
            if p.get('request_per_s') is None:
                continue
            backend = p.get('backend')
            settings = run.get('server_execution', {}).get(backend, {})
            execution = settings.get('forecast_execution') or p.get('forecast_execution') or doc.get('forecast_execution')
            if isinstance(execution, dict):
                execution = execution.get(backend)
            if backend == 'vtsfm':
                arm, point_rep = (precision if group == 'precision' else execution or label), rep
            elif group == 'compile':  # the native backend is always eager: one arm, two runs per round
                arm, point_rep = 'native', f"{rep}{label[0]}"
            else:
                arm, point_rep = f'native-{precision}', rep
            yield _point(group, adapter, arm, p['case'], point_rep, _measure(p), clients=p.get('clients'),
                         config=dict(config, backend=backend, status=p.get('status'), run_status=run.get('status'),
                                     execution=execution, precision=precision, parity_reference=f'native-{precision}',
                                     payload=p.get('payload_form'), requests=p.get('requests'), warmups=p.get('warmups'),
                                     harness='scripts/test-models.sh --profile performance',
                                     **settings, **_geometry(p['case'])),
                         max_abs_error=_max_error(p.get('parity') or []), parity_ok=_parity_ok(p.get('parity') or []),
                         source=path)


def compile_group(root):
    yield from _test_models(root, 'compile')


def precision(root):
    yield from _test_models(root, 'precision')


def moirai_fused_attention(root):
    base = root / 'moirai-fused-attention'
    rows = []
    grid = base / 'grid' / 'grid.csv'
    if grid.exists():
        with grid.open() as handle:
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
                                 backend='native', input_kind='synthetic', boundary='direct model call', smoke_only=not grid.exists(),
                                 harness='benchmarks.moirai_attention'),
                     tags=[] if row.get('status') == 'ok' else [row.get('status') or 'error'],
                     source=base)


def continuous_batching(root, modes=('whole', 'continuous')):
    base = root / 'continuous-batching'
    # Earlier rounds stored only TimesFM and omitted the adapter directory.
    for run_dir in sorted([*base.glob('round*'), *base.glob('*/round*')]):
        match = re.fullmatch(r'round(\d+)', run_dir.name)
        if not match:
            continue
        rep = int(match[1])
        adapter = 'timesfm25' if run_dir.parent == base else run_dir.parent.name
        manifest_path = run_dir / 'manifest.json'
        raw = manifest_path.read_bytes() if manifest_path.is_file() else b'{}'
        manifest = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if manifest.get('adapter', adapter) != adapter:
            raise ValueError(f'Wrong adapter directory for {run_dir}')
        reference = manifest.get('parity_reference_mode')
        for path in sorted(run_dir.glob('*/*.json')):
            mode, scenario = path.parent.name, path.stem
            if mode not in modes or scenario.startswith(('expected', 'warmup')):
                continue
            result = _json(path)
            if result.get('manifest_sha256', digest) != digest:
                raise ValueError(f'Wrong continuous manifest for {path}')
            if result.get('mode', mode) != mode or result.get('scenario', scenario) != scenario:
                raise ValueError(f'Wrong continuous mode or scenario for {path}')
            metrics = _measure(result)
            for key in ('offered_sojourn_p95_ms', 'dispatch_lag_p95_ms', 'rejection_rate', 'metrics_queue_mean_ms'):
                if result.get(key) is not None:
                    metrics[key] = result[key]
            # The first mode supplies the untimed reference. Later modes assert the four cases against it.
            checked = (reference and mode != reference and result.get('offered')
                       and result.get('completed') == result.get('offered') and not result.get('failed'))
            config = _environment(manifest)
            selected = result.get('server_execution', {})
            for key in ('precision', 'execution', 'toto_unit_scaling_mode', 'attention', 'block_graph_requested'):
                if key in selected:
                    config[key] = selected[key]
            config.update(checkpoint=manifest.get('revision'), status=result.get('status'),
                          slots=1 if mode == 'single' else 4, forecast_batch_rows=None if mode == 'single' else 8,
                          forecast_mode='block' if mode == 'continuous' else 'whole', requests=result.get('offered'),
                          warmups=manifest.get('warmup_requests_per_scenario'), queue_limit=manifest.get('queue_limit'),
                          prefill_group_steps=manifest.get('continuous_prefill_group_steps') if mode == 'continuous' else None,
                          parity_reference=reference, parity_scope='untimed serving cases',
                          boundary=result.get('timing_boundary'), harness='benchmarks.continuous')
            yield _point('continuous-batching', adapter, mode, scenario, rep, metrics, config=config,
                         parity_ok=True if checked else None, tags=['reference'] if mode == reference else [], source=path)


def timesfm_flip_decode(root):
    path = root / 'timesfm-flip-decode' / 'flip.json'
    if not path.exists():
        return
    doc = _json(path)
    native = doc.get('native') or {}
    config = _environment(native.get('runtime') or {})
    config.update(_environment(native), commit=doc.get('revision'), parity_reference='native-fp32',
                  native_archive_sha256=doc.get('archive_sha256'))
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
                     config=dict(config, batch_rows=b, context=c, horizon=h, case=doc.get('case'),
                                 timesfm_flip_layout=arm.rsplit('-', 2)[0],
                                 boundary='direct runtime call', smoke_only=len(result.get('direct_samples_ms', [])) == 1,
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
        tags = [] if arm == 'serial' or 'labels_equal' not in parity else [
            f"labels-{'equal' if parity['labels_equal'] else 'differ'}"]
        yield _point('anomaly-calibration', 'toto2', arm, f"chiller6-c{r['train']}-h{r['holdout']}", 1, metrics,
                     workload='chiller6-recipe',
                     config=dict(_environment(r), backend='recipe', batch_rows=r.get('batch_size'),
                                 context=r['train'], horizon=r['holdout'], coverage=r.get('coverage'),
                                 seed=r.get('seed'), values_match_doc=r.get('values_match_doc'),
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
    for point in points:
        commit = point['config'].get('commit')
        if commit and not commit.startswith(revision):
            raise ValueError(f"Measured revision {commit} differs from {revision} in {point['source']}")
    return points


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
    names, skipped = set(), []
    uploaded = []
    for p in points:
        name = run_name(p)
        if name in names:
            skipped.append({'name': name, 'error': 'duplicate run name'})
            continue
        names.add(name)
        uploaded.append(p)
        job_type = ROLES.get(p['group'], {}).get(p['arm'], p['arm'])
        config = {'adapter': p['adapter'], 'backend': 'vtsfm', 'arm': p['arm'],
                  'clients': p['clients'], 'offered_rps': p['rate'], 'workload': p['workload'], 'repeat': p['rep'],
                  'precision': 'fp32', 'execution': 'eager', 'commit': args.revision, 'source': p['source'],
                  **{k: v for k, v in p['config'].items() if v is not None}}
        tags = [p['group'], p['adapter'], job_type, 'phase-b', parity_tag(p['parity_ok']), *p['tags']]
        metrics = dict(p['metrics'])
        if p['max_abs_error'] is not None:
            metrics['max_abs_error'] = p['max_abs_error']
        run = init(args, group=p['group'], job_type=job_type, name=name, tags=tags, config=config,
                   notes=f"{p['group']}: {p['arm']} on {p['adapter']} {p['shape']}")
        if run is not None:
            run.log(metrics)
            run.summary.update(metrics)
            run.finish()
    summaries = upload_summaries(args, init, uploaded)
    return {'uploaded': len(names), 'skipped': skipped, 'summaries': summaries,
            'by_group': {g: sum(p['group'] == g for p in uploaded) for g in dict.fromkeys(p['group'] for p in uploaded)}}


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _eligible(point):
    """Keep failed and smoke runs visible without reporting speedups from them."""
    config, metrics = point['config'], point['metrics']
    if config.get('smoke_only') or point['parity_ok'] is False:
        return False
    if any(config.get(key) not in (None, 'ok', 'passed') for key in ('status', 'run_status', 'measurement_status')):
        return False
    if any(metrics.get(key) for key in ('failed', 'cancelled', 'rejected')):
        return False
    if config.get('requests') is not None and metrics.get('completed') != config['requests']:
        return False
    if point['group'] == 'anomaly-calibration' and point['arm'] == 'batched':
        return point['parity_ok'] is True
    return True


def upload_summaries(args, init, points):
    columns = ['adapter', 'workload', 'shape', 'clients', 'offered_rps', 'baseline_arm', 'optimized_arm',
               'baseline_req_s', 'optimized_req_s', 'speedup', 'baseline_p50_ms', 'optimized_p50_ms',
               'baseline_p99_ms', 'optimized_p99_ms', 'peak_mem_delta_mib', 'repeats', 'ratio_metric']
    cells = {}
    for p in points:
        if _eligible(p):
            cell = (p['group'], p['adapter'], p['shape'], p['clients'], p['rate'], p['arm'])
            key = (p['rep'], p['config'].get('requests'), p['config'].get('payload'), p['config'].get('harness'),
                   p['config'].get('plan_sha256'))
            cells.setdefault(cell, {})[key] = p
    out = {}
    for group, pairs in PAIRS.items():
        rows = []
        for base_arm, opt_arm in pairs:
            for (g, adapter, shape, clients, rate, arm), optimized in cells.items():
                if g != group or arm != opt_arm:
                    continue
                baseline = cells.get((group, adapter, shape, clients, rate, base_arm), {})
                matched = baseline.keys() & optimized.keys()
                if not matched:
                    continue
                bases = [baseline[key] for key in matched]
                opts = [optimized[key] for key in matched]
                med = lambda ps, k: _median([q['metrics'].get(k) for q in ps])  # noqa: E731
                throughput = 'request_per_s' if med(opts, 'request_per_s') else 'series_per_s'
                b_tp, o_tp = med(bases, throughput), med(opts, throughput)
                b50, o50 = med(bases, 'p50_ms'), med(opts, 'p50_ms')
                speedup = o_tp / b_tp if b_tp and o_tp else (b50 / o50 if b50 and o50 else None)
                metric = throughput if b_tp and o_tp else 'p50_ms'
                if speedup is None and med(bases, 'wall_s') and med(opts, 'wall_s'):
                    speedup = med(bases, 'wall_s') / med(opts, 'wall_s')  # whole-recipe wall time
                    metric = 'wall_s'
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
                rows.append([adapter, opts[0]['workload'], shape, clients, rate, base_arm, opt_arm,
                             med(bases, 'request_per_s'), med(opts, 'request_per_s'), speedup,
                             b50, o50, med(bases, 'p99_ms'), med(opts, 'p99_ms'), memory, len(matched), metric])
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
