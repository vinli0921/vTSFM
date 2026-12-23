"""Run several forecasting models on one GPU at the same time, one benchmark runner per model.

Each model keeps its own Python environment, so the coordinator starts one
`benchmarks.engines.run` process per model. The runners use the same engine
order and meet at a file barrier before and after every timed window, so each
engine serves all models together. Each model's W3 rate is its share of the
total offered rate, and every window has the same length.

GPU processes started under this coordinator count as peers. Any other process
on the GPU is still refused, and nothing outside this run is ever signalled.

    python -m benchmarks.engines.colocate config.json

The config is JSON:

    {"output": "runs/colocate-equal", "gpu": 0, "engines": ["fastapi", "vtsfm-whole-wide-fused"],
     "workloads": ["w3"], "total_rates": [20, 40, 80], "duration_s": 30, "rounds": 3, "requests": 100,
     "vtsfm_gpu_memory_utilization": 0.2, "args": ["--precision", "fp32", "--counterbalance"],
     "models": {"toto2": {"python": ".venv-toto2/bin/python", "cases": "cases-toto2.json", "share": 0.5,
                          "reference_dir": null, "args": ["--baseline-fast-scaling"]}, ...}}

A model without a `reference_dir` first gets native references, made one model
at a time on the idle GPU.

Experimental: `"gpu_lease": {"targets_ms": {"toto2": 67, "moirai2": 39}, "holders": 1}`
starts a vtsfm.gpu_lease coordinator for the run, so the vTSFM engines take
turns on the GPU earliest deadline first. Baseline engines ignore it.

A model may carry `"env": {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "40"}`: extra environment for that
model's runner and the servers it starts, e.g. a per-model MPS thread share when the run starts an MPS
daemon (see VTSFM_BENCH_OWN_MPS in run.py). References are made without it.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
COLOCATE_ROOT_ENV = 'VTSFM_BENCH_COLOCATE_ROOT'
MODELS = ('toto2', 'moirai2', 'timesfm25')


def load_config(path):
    config = json.loads(Path(path).read_text())
    models = config.get('models') or {}
    if len(models) < 2 or set(models) - set(MODELS):
        raise ValueError(f'Co-location needs at least two of {MODELS}')
    shares = [float(model['share']) for model in models.values()]
    if any(share <= 0 for share in shares) or abs(sum(shares) - 1) > 1e-6:
        raise ValueError('Model shares must be positive and sum to 1')
    rates = [float(rate) for rate in config.get('total_rates', [])]
    if 'w3' in config.get('workloads', ['w3']) and (not rates or len(set(rates)) != len(rates)
                                                     or any(rate <= 0 for rate in rates)):
        raise ValueError('W3 needs unique positive total_rates')
    lease = config.get('gpu_lease')
    if lease is not None:
        targets = lease.get('targets_ms') or {}
        if set(targets) != set(models) or any(not float(target) > 0 for target in targets.values()):
            raise ValueError('gpu_lease.targets_ms needs a positive target for every model')
    for name, model in models.items():
        extra = model.get('env') or {}
        if not isinstance(extra, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in extra.items()):
            raise ValueError(f'{name}.env must map names to string values')
    if not 0 < float(config.get('duration_s', 30)):
        raise ValueError('duration_s must be positive')
    return config


def model_rates(total_rates, share):
    """Per-model W3 rates, kept in total-rate order so peers match points by position."""
    rates = [round(rate * share, 4) for rate in total_rates]
    if len(set(rates)) != len(rates) or any(rate <= 0 for rate in rates):
        raise ValueError(f'Share {share} gives repeated or zero rates {rates}')
    return rates


def runner_command(config, name, model, output, *, reference_only=False):
    command = [str(model['python']), '-m', 'benchmarks.engines.run', '--adapter', name,
               '--cases', str(model['cases']), '--gpu', str(config.get('gpu', 0)),
               '--rounds', '1' if reference_only else str(config.get('rounds', 3)),
               '--requests', str(config.get('requests', 100)),
               '--vtsfm-gpu-memory-utilization', str(config.get('vtsfm_gpu_memory_utilization', .2))]
    if config.get('workloads'):
        command += ['--workloads', *config['workloads']]
    if config.get('total_rates'):
        command += ['--rates', *map(str, model_rates(config['total_rates'], float(model['share'])))]
    if reference_only:
        return command + ['--output', str(output / 'references' / name), '--reference-only',
                          '--engines', 'fastapi']
    command += ['--output', str(output / name), '--engines', *config['engines'],
                '--reference-dir', str(model['reference_dir']),
                '--colocate-dir', str(output / 'barrier'), '--colocate-parties', str(len(config['models'])),
                '--colocate-duration-s', str(config.get('duration_s', 30))]
    if config.get('gpu_lease'):
        command += ['--gpu-lease', str(output / 'gpu-lease.sock'),
                    '--gpu-lease-target-ms', str(config['gpu_lease']['targets_ms'][name])]
    for key in ('ray_overlay', 'triton_binary', 'triton_python', 'triton_stub'):
        if model.get(key):
            command += [f'--{key.replace("_", "-")}', str(model[key])]
    return command + [*config.get('args', []), *model.get('args', [])]


def _stop(children):
    for child in children.values():
        if child.poll() is None:
            child.send_signal(signal.SIGTERM)
    deadline = time.monotonic() + 120
    for child in children.values():
        try:
            child.wait(timeout=max(1., deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Print the runner commands and exit')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output = Path(config['output']).resolve()
    env = {**os.environ, COLOCATE_ROOT_ENV: str(os.getpid())}
    models = config['models']
    if args.dry_run:
        for name, model in models.items():
            if not model.get('reference_dir'):
                print(' '.join(runner_command(config, name, model, output, reference_only=True)))
            print(' '.join(runner_command(config, name, {**model, 'reference_dir': model.get('reference_dir')
                                                         or output / 'references' / name}, output)))
        return 0
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    summary = dict(status='running', commit=commit, config=config, pid=os.getpid(), models={})

    def save():
        (output / 'colocate.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')

    save()
    # References first, one model at a time on the idle GPU.
    for name, model in models.items():
        if model.get('reference_dir'):
            continue
        command = runner_command(config, name, model, output, reference_only=True)
        with open(output / f'reference-{name}.log', 'wb') as log:
            code = subprocess.run(command, cwd=ROOT, env={k: v for k, v in env.items() if k != COLOCATE_ROOT_ENV},
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            summary.update(status='failed', error=f'{name} reference exited {code}')
            save()
            return 2
        model['reference_dir'] = str(output / 'references' / name)
    (output / 'barrier').mkdir()
    children, logs = {}, {}
    coordinator = None
    if config.get('gpu_lease'):
        sys.path.insert(0, str(ROOT / 'src'))
        from vtsfm.gpu_lease import LeaseCoordinator

        coordinator = LeaseCoordinator(str(output / 'gpu-lease.sock'),
                                       int(config['gpu_lease'].get('holders', 1))).start()
    try:
        for name, model in models.items():
            command = runner_command(config, name, model, output)
            summary['models'][name] = dict(command=command, rates=model_rates(config['total_rates'], float(model['share']))
                                           if config.get('total_rates') else None)
            logs[name] = open(output / f'{name}.log', 'wb')
            children[name] = subprocess.Popen(command, cwd=ROOT, env={**env, **(model.get('env') or {})},
                                              stdout=logs[name], stderr=subprocess.STDOUT)
        save()
        while any(child.poll() is None for child in children.values()):
            failed = [name for name, child in children.items() if child.poll() not in (None, 0)]
            if failed and not (output / 'barrier' / 'abort').exists():
                # Release peers waiting at a barrier the failed runner will never reach.
                (output / 'barrier' / 'abort').write_text(f'{failed}\n')
            time.sleep(1)
    except BaseException:
        (output / 'barrier' / 'abort').write_text('coordinator stopped\n')
        _stop(children)
        raise
    finally:
        if coordinator is not None:
            summary['gpu_lease_grants'] = len(coordinator.grants)
            coordinator.close()
        for log in logs.values():
            log.close()
        for name, child in children.items():
            summary['models'].setdefault(name, {})['returncode'] = child.returncode
        summary['status'] = 'passed' if children and all(c.returncode == 0 for c in children.values()) else 'failed'
        save()
    return 0 if summary['status'] == 'passed' else 2


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    sys.exit(main())
