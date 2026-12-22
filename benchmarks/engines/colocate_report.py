"""Summarize a co-located run: per-model share within a latency target, goodput and cost.

A request is in target when it completed, matched the native reference, and its
sojourn time (offered arrival to decoded reply) was at most k times that model's
unloaded single-request latency. Rejected, failed and mismatched requests count
as misses. Goodput is in-target requests per second of the offered window.

    python -m benchmarks.engines.colocate_report RUN_DIR --unloaded toto2=0.0735 moirai2=0.05 \
        timesfm25=0.2 --price-per-gpu-hour 3.67
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

TARGETS = (2., 5., 10.)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    x = (len(values) - 1) * q
    i = int(x)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (x - i)


def load_points(run):
    """Return {(engine, point index): {model: [point per round]}} for co-located points."""
    config = json.loads((run / 'colocate.json').read_text())['config']
    points = defaultdict(lambda: defaultdict(list))
    for model in config['models']:
        for path in sorted((run / model).glob('round-*-*/*/point.json')):
            point = json.loads(path.read_text())
            key = point.get('colocate_key')
            if key is None:
                continue
            # Keys look like r{round}-{engine}-p{index}.
            engine, index = key.split('-', 1)[1].rsplit('-p', 1)
            points[engine, int(index)][model].append(point)
    return config, points


def in_target(sample, limit):
    return (sample.get('status') == 'passed' and 'parity_error' not in sample
            and sample.get('sojourn_s') is not None and sample['sojourn_s'] <= limit)


def summarize(config, points, unloaded, price, targets=TARGETS):
    duration = float(config.get('duration_s', 30))
    shares = {name: float(model['share']) for name, model in config['models'].items()}
    rows = []
    for (engine, index), by_model in sorted(points.items()):
        total_rates = config.get('total_rates') or []
        row = dict(engine=engine, index=index, total_rate=total_rates[index] if index < len(total_rates) else None,
                   models={}, rounds=min(len(v) for v in by_model.values()),
                   complete=set(by_model) == set(shares))
        for model, rounds in sorted(by_model.items()):
            samples = [s for point in rounds for s in point.get('samples', [])]
            offered = sum(point.get('offered', 0) for point in rounds)
            sojourn = [s['sojourn_s'] for s in samples if s.get('status') == 'passed' and s.get('sojourn_s') is not None]
            entry = dict(offered=offered, completed=sum(point.get('completed', 0) for point in rounds),
                         rejected=sum(point.get('rejected', 0) for point in rounds),
                         failed=sum(point.get('failed', 0) for point in rounds),
                         parity_failures=sum(point.get('parity_failures', 0) for point in rounds),
                         rate=statistics.mean(point['rate'] for point in rounds) if rounds[0].get('rate') else None,
                         p50_s=percentile(sojourn, .5), p99_s=percentile(sojourn, .99), share={}, goodput={})
            for k in targets:
                hits = sum(in_target(s, k * unloaded[model]) for s in samples)
                entry['share'][k] = hits / offered if offered else None
                entry['goodput'][k] = hits / (duration * len(rounds)) if rounds else None
            row['models'][model] = entry
        row['worst_share'] = {k: min((m['share'][k] for m in row['models'].values() if m['share'][k] is not None),
                                     default=None) for k in targets}
        row['goodput'] = {k: sum(m['goodput'][k] or 0 for m in row['models'].values()) for k in targets}
        row['cost_per_million'] = {k: (price / (row['goodput'][k] * 3600) * 1e6 if price and row['goodput'][k] else None)
                                   for k in targets}
        rows.append(row)
    return rows


def render(config, rows, unloaded, price, targets=TARGETS):
    f = lambda x, n=2: 'n/a' if x is None else f'{x:.{n}f}'  # noqa: E731
    pct = lambda x: 'n/a' if x is None else f'{x:.0%}'  # noqa: E731
    models = list(config['models'])
    shares = ', '.join(f"{m} {float(config['models'][m]['share']):.0%}" for m in models)
    latency = ', '.join(f'{m} {unloaded[m] * 1000:.0f} ms' for m in models)
    window = float(config.get('duration_s', 30))
    out = ['# Co-located models on one GPU', '',
           f'Models and shares: {shares}. Window {window:g} s per point. Unloaded latency: {latency}. '
           f"Target = k x unloaded latency. GPU price {price if price else 'n/a'} per hour.", '']
    for k in targets:
        out += [f'## Target k = {k:g}', '',
                '| Engine | Total offered req/s | ' + ' | '.join(f'{m} in target' for m in models)
                + ' | Worst tenant | Goodput req/s | Cost per million in-target |',
                '|' + '---|' * (len(models) + 5)]
        for row in rows:
            cells = [pct(row['models'].get(m, {}).get('share', {}).get(k)) for m in models]
            out.append(f"| {row['engine']} | {f(row['total_rate'], 0)} | " + ' | '.join(cells)
                       + f" | {pct(row['worst_share'][k])} | {f(row['goodput'][k], 1)} | {f(row['cost_per_million'][k])} |")
        out.append('')
    out += ['## Latency and correctness', '',
            '| Engine | Total offered req/s | Model | Rate | p50 s | p99 s | Completed/offered | Rejected | Failed | Parity failures |',
            '|---|---|---|---|---|---|---|---|---|---|']
    for row in rows:
        for m in models:
            e = row['models'].get(m)
            if e is None:
                out.append(f"| {row['engine']} | {f(row['total_rate'], 0)} | {m} | missing | | | | | | |")
                continue
            out.append(f"| {row['engine']} | {f(row['total_rate'], 0)} | {m} | {f(e['rate'], 1)} | {f(e['p50_s'])} | "
                       f"{f(e['p99_s'])} | {e['completed']}/{e['offered']} | {e['rejected']} | {e['failed']} | {e['parity_failures']} |")
    problems = [f"{row['engine']} point {row['index']}: missing models" for row in rows if not row['complete']]
    out += ['', 'Problems: ' + ('; '.join(problems) if problems else 'none.')]
    return '\n'.join(out) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--unloaded', nargs='+', required=True, metavar='MODEL=SECONDS',
                        help="Each model's unloaded single-request latency, measured alone on the same GPU")
    parser.add_argument('--targets', nargs='+', type=float, default=list(TARGETS))
    parser.add_argument('--price-per-gpu-hour', type=float, help='GPU-hour price used for the cost column')
    args = parser.parse_args(argv)
    unloaded = {}
    for item in args.unloaded:
        name, _, value = item.partition('=')
        unloaded[name] = float(value)
    config, points = load_points(args.run)
    missing = set(config['models']) - unloaded.keys()
    if missing:
        parser.error(f'Missing unloaded latency for {sorted(missing)}')
    rows = summarize(config, points, unloaded, args.price_per_gpu_hour, args.targets)
    (args.run / 'colocate-report.json').write_text(json.dumps(dict(unloaded_s=unloaded, price_per_gpu_hour=args.price_per_gpu_hour,
                                                                    targets=args.targets, rows=rows), indent=1) + '\n')
    text = render(config, rows, unloaded, args.price_per_gpu_hour, args.targets)
    (args.run / 'colocate-report.md').write_text(text)
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
