"""Upload finished vTSFM benchmark results to Weights & Biases, one run per measured point.

Runs are grouped by optimization (``group``) and split into arms (``job_type``), so the
W&B workspace shows one row per optimization with its baseline and optimized arms. Uploading
reads result directories that a harness already wrote; nothing here runs inside a timed region.

  python -m benchmarks.wandb_upload engines RUN_DIR... --revision e3cef7c [--dry-run]

Set WANDB_MODE=offline on a machine without network and ``wandb sync`` later.
"""

import argparse
import json
import os
from pathlib import Path
import re
import statistics

PROJECT = os.environ.get('VTSFM_WANDB_PROJECT', 'vtsfm-a100-final')
ENTITY = os.environ.get('VTSFM_WANDB_ENTITY')  # None: the login's default entity

# Cross-engine harness (benchmarks.engines.run) engine -> (group, job_type).
# TimesFM W4 points move to the continuous-batching group (see _engine_group).
ENGINE_ARMS = {
    'native': ('end-to-end', 'native-direct'),
    'fastapi': ('end-to-end', 'native'),
    'vtsfm-whole': ('end-to-end', 'optimized'),
    'vtsfm-continuous': ('continuous-batching', 'optimized'),
    'ray': ('end-to-end', 'ray'),
    'triton': ('end-to-end', 'triton'),
    'triton-compiled': ('end-to-end', 'triton-compiled'),
}
POINT_METRICS = ('request_s', 'series_s', 'p50_ms', 'p95_ms', 'p99_ms', 'mean_ms', 'wall_s', 'offered',
                 'completed', 'rejected', 'failed', 'served_series', 'realized_offer_s', 'max_abs_error',
                 'warmed_nvml_mib', 'peak_nvml_mib', 'peak_allocated_mib', 'peak_reserved_mib')

_CASE = re.compile(r'-b(?P<b>\d+)-c(?P<c>\d+)(?:-h(?P<h>\d+))?')


def _geometry(case):
    match = _CASE.search(case or '')
    if not match:
        return {}
    horizon = int(match['h']) if match['h'] else (1024 if 'metropt' in case and match['c'] == '512' else 96)
    return {'batch_rows': int(match['b']), 'context': int(match['c']), 'horizon': horizon}


def parity_tag(parity_ok):
    """Tag from the harness's own pass/fail decision (True, False or None for not checked).

    The harnesses gate on atol + rtol * |native| (and calibration on its own tolerance),
    so re-thresholding a max absolute error here would mislabel passing runs.
    """
    if parity_ok is None:
        return 'parity-unchecked'
    return 'parity-pass' if parity_ok else 'parity-fail'


def mib(metrics):
    """Peak device memory in MiB from whichever telemetry a harness recorded, else None."""
    for key, scale in (('peak_resident_gpu_bytes', 2**-20), ('peak_nvml_mib', 1), ('peak_alloc_mib', 1)):
        if metrics.get(key) is not None:
            return metrics[key] * scale
    return None


def delta(optimized, baseline):
    return None if optimized is None or baseline is None else optimized - baseline


def p99_change_pct(optimized, baseline):
    return None if not baseline or optimized is None else (optimized / baseline - 1) * 100


def _engine_group(adapter, engine, workload):
    group, arm = ENGINE_ARMS.get(engine, ('end-to-end', engine))
    if workload == 'W4' and adapter == 'timesfm25' and engine in ('vtsfm-whole', 'vtsfm-continuous'):
        return 'continuous-batching', 'baseline' if engine == 'vtsfm-whole' else 'optimized'
    return group, arm


def _init(args, **kwargs):
    if args.dry_run:  # wandb is not a project dependency; a dry run must not need it.
        print(json.dumps({k: v for k, v in kwargs.items() if k != 'config'}, default=str))
        return None
    import wandb

    return wandb.init(project=args.project, entity=args.entity, reinit='finish_previous', **kwargs)


def upload_engines(args):
    """One run per qualified repeat of the cross-engine matrix, plus a summary run per group."""
    from benchmarks.engines.report import summarize

    report = summarize(args.roots, args.revision)
    if args.report_json:
        args.report_json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    sources = {source['adapter']: source for source in report['sources']}
    uploaded, skipped = 0, []
    for cell in ([] if args.summary_only else report['cells']):
        adapter, engine = cell['adapter'], cell['engine']
        source = sources.get(adapter)
        if source is None:
            continue
        group, arm = _engine_group(adapter, engine, cell['workload'])
        base_config = {
            'adapter': adapter, 'backend': engine, 'arm': arm, 'workload': cell['workload'], 'case': cell['case'],
            'offered_rps': cell['offered_rate'], 'boundary': cell['boundary'], 'slots': 4 if engine.startswith('vtsfm') else 1,
            'forecast_mode': 'block' if engine == 'vtsfm-continuous' else 'whole', 'precision': 'fp32',
            'execution': 'eager', 'payload': 'json', 'commit': source['commit'], 'gpu': source['gpu'].get('name'),
            'driver': source['gpu'].get('driver'), 'torch': source['packages'].get('torch'),
            'vllm': source['packages'].get('vllm'), 'model': source['model'], 'checkpoint': source['checkpoint'],
            'harness': 'benchmarks.engines.run', **_geometry(cell['case']),
        }
        for repeat in cell['repeats']:
            if 'error' in repeat:
                skipped.append({'source': repeat.get('source'), 'error': repeat['error']})
                continue
            name = f"{group}/{adapter}/{arm}/{cell['workload']}-{cell['case']}" + (
                f"-r{cell['offered_rate']:g}" if cell['offered_rate'] else '') + f"-rep{repeat['round']}"
            # summarize() keeps a repeat only if every request passed the harness parity gate.
            checked = repeat.get('max_abs_error') is not None
            tags = [group, adapter, arm, cell['workload'].lower(), 'main', parity_tag(True if checked else None)]
            run = _init(args, group=group, job_type=arm, name=name, tags=tags,
                        config={**base_config, 'repeat': repeat['round'], 'http_position': repeat.get('http_position'),
                                'requests': repeat['offered'], 'source': repeat['source']},
                        notes=f'{engine} on {adapter}, {cell["workload"]} {cell["case"]}')
            metrics = {key: repeat.get(key) for key in POINT_METRICS if repeat.get(key) is not None}
            if repeat.get('slo_met') is not None:
                metrics['slo_met'] = int(bool(repeat['slo_met']))
            if run is not None:
                run.log(metrics)
                run.summary.update(metrics)
                run.finish()
            uploaded += 1
    _engines_summary(args, report)
    print(json.dumps({'uploaded': uploaded, 'skipped': skipped, 'issues': report['issues']}, indent=2))


def _engines_summary(args, report):
    """Ratio table per group: optimized vs baseline on matching (adapter, workload, case, rate)."""
    cells = {(c['adapter'], c['engine'], c['workload'], c['case'], c['offered_rate']): c
             for c in report['cells'] if c.get('request_s')}
    pairs = {'end-to-end': ('fastapi', 'vtsfm-whole'), 'continuous-batching': ('vtsfm-whole', 'vtsfm-continuous')}
    for group, (base_engine, opt_engine) in pairs.items():
        rows = []
        for key, opt in cells.items():
            adapter, engine, workload, case, rate = key
            if engine != opt_engine:
                continue
            if group == 'continuous-batching' and not (adapter == 'timesfm25' and workload == 'W4'):
                continue
            if group == 'end-to-end' and adapter == 'timesfm25' and workload == 'W4':
                continue
            base = cells.get((adapter, base_engine, workload, case, rate))
            if base is None:
                continue
            rows.append([adapter, workload, case, rate, base['request_s'], opt['request_s'],
                         opt['request_s'] / base['request_s'], base.get('p99_ms'), opt.get('p99_ms'),
                         p99_change_pct(opt.get('p99_ms'), base.get('p99_ms')),
                         delta(opt.get('peak_nvml_mib'), base.get('peak_nvml_mib')),
                         opt.get('slo_met'), base.get('slo_met')])
        if not rows:
            continue
        columns = ['adapter', 'workload', 'case', 'offered_rps', 'baseline_req_s', 'optimized_req_s', 'speedup',
                   'baseline_p99_ms', 'optimized_p99_ms', 'p99_change_pct', 'peak_mem_delta_mib',
                   'optimized_slo_met', 'baseline_slo_met']
        run = _init(args, group=group, job_type='summary', name=f'{group}/summary', tags=[group, 'summary'],
                    config={'baseline': base_engine, 'optimized': opt_engine, 'revision': report['target_revision']})
        if run is None:
            continue
        speedups = [row[6] for row in rows]
        highest = {f"{r['adapter']}/{r['engine']}": r['rate'] for r in report['w3_highest_passing_rate']
                   if r['rate'] is not None and r['engine'] in (base_engine, opt_engine)}
        log_summary(run, columns, rows, speedups, {'highest_passing_rate': highest} if highest else {})


def upload_phase_b(args):
    from benchmarks.wandb_phase_b import upload

    print(json.dumps(upload(args, _init), indent=2, default=str))


def log_summary(run, columns, rows, speedups, extra=None):
    """Log the ratio table and the speedup scalars to history (charts) and to the run summary."""
    import wandb

    scalars = {'cells': len(rows), 'median_speedup': statistics.median(speedups),
               'max_speedup': max(speedups), 'min_speedup': min(speedups)}
    run.log({'ratios': wandb.Table(columns=columns, data=rows), **scalars})
    run.summary.update({**scalars, **(extra or {})})
    run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project', default=PROJECT)
    parser.add_argument('--entity', default=ENTITY)
    parser.add_argument('--dry-run', action='store_true', help='Print the runs instead of uploading')
    sub = parser.add_subparsers(dest='harness', required=True)
    engines = sub.add_parser('engines', help='benchmarks.engines.run output directories')
    engines.add_argument('roots', type=Path, nargs='+')
    engines.add_argument('--revision', required=True)
    engines.add_argument('--report-json', type=Path, help='Also write the qualified report here')
    engines.add_argument('--summary-only', action='store_true', help='Upload only the per-group summary runs')
    engines.set_defaults(func=upload_engines)
    phase_b = sub.add_parser('phase-b', help='benchmarks/wandb_phase_b.sh output directory')
    phase_b.add_argument('root', type=Path)
    phase_b.add_argument('--revision', required=True)
    phase_b.set_defaults(func=upload_phase_b)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
