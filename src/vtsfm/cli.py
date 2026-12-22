"""Serving commands and environment checks; help/dry-run are CPU safe."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys

from vtsfm.config import (
    DEFAULT_PORT, FORECAST_BATCH_ROWS_ENV, MAX_FORECAST_BATCH_ROWS, PYTHON_VERSION, serving_pins,
)
from vtsfm.adapters import get_adapter, list_adapters
from vtsfm.adapters.moirai2.spec import (
    BLOCK_GRAPH_ENV as MOIRAI_BLOCK_GRAPH_ENV, FORECAST_GRAPH_ENV as MOIRAI_FORECAST_GRAPH_ENV,
    BATCHED_GRAPH_ROWS, BATCHED_GRAPH_SLOTS, MOIRAI_ATTENTION_ENV, forecast_graph_mode as moirai_graph_mode,
    resolve_attention_config, validate_forecast_graph_admission,
)
from vtsfm.adapters.timesfm25.spec import (
    COMPILE_SCOPE_ENV as TIMESFM_COMPILE_SCOPE_ENV, FLIP_LAYOUT_ENV as TIMESFM_FLIP_LAYOUT_ENV,
    compile_scope as timesfm_compile_scope, flip_layout as timesfm_flip_layout,
)
from vtsfm.adapters.toto2.spec import (
    BLOCK_GRAPH_ENV as TOTO_BLOCK_GRAPH_ENV, UNIT_SCALING_ENV,
    compile_scope as toto_compile_scope, unit_scaling_mode as toto_unit_scaling_mode,
)
from vtsfm.adapters.timesfm25.graph_config import (
    FORECAST_GRAPH_SHAPE, FORECAST_MODE_ENV, FORECAST_MODES, FORECAST_SHAPE_ENV, FUSED_GRAPH_SHAPE,
    resolve_fixed_forecast_shape, validate_fixed_forecast_admission, validate_fixed_forecast_execution,
)
from vtsfm.adapters.timesfm25.patch_statistics_config import EAGER_PATCH_STATS_ENV, validate_eager_patch_stats
from vtsfm.adapters.toto2.graph_config import (
    FUSED_GRAPH_ROWS, FUSED_GRAPH_SLOTS, GRAPH_SCALING_MODE, GRAPH_SHAPE_ENV,
    parse_graph_shape, validate_graph_execution, validate_graph_shape,
)
from vtsfm.admission import FORECAST_LIMITS_ENV, resolve_adapter_limits, resolve_cost
from vtsfm.compilation import EXECUTION_ENV, EXECUTION_MODES, execution_mode
from vtsfm.stepping import (
    BLOCK_ADAPTERS, CONTINUOUS_ENV, MOIRAI_BLOCKS_ENV, PREFILL_GROUP_STEPS_ENV, STEP_CALLS_ENV, TOTO_BLOCKS_ENV,
    block_graph_enabled, require_block_opt_in,
)
from vtsfm.precision import PRECISION_ENV, PRECISIONS, TF32_OVERRIDE_ENV, validate_precision


def _check_address(host: str, port: int, benchmark: bool) -> None:
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('port must be an integer in [1,65535]')
    if not host:
        raise ValueError('host cannot be empty')
    if benchmark and host not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('benchmark diagnostic RPC must bind to a loopback address')


def _environment(benchmark: bool = False) -> dict[str, str]:
    environment = dict(os.environ)
    environment['OMP_NUM_THREADS'] = '4' if benchmark else environment.get('OMP_NUM_THREADS', '4')
    environment['HF_HUB_DISABLE_TELEMETRY'] = '1'
    environment.pop('VLLM_SERVER_DEV_MODE', None)
    environment.pop(FORECAST_MODE_ENV, None)
    environment.pop(FORECAST_SHAPE_ENV, None)
    environment.pop(EAGER_PATCH_STATS_ENV, None)
    environment.pop(GRAPH_SHAPE_ENV, None)
    environment.pop(MOIRAI_FORECAST_GRAPH_ENV, None)
    return environment


def build_vllm_command(backend: str = 'vtsfm', host: str = '127.0.0.1',
                       port: int = DEFAULT_PORT, benchmark: bool = False,
                       adapter: str = 'chronos2', max_num_seqs: int | None = None,
                       forecast_batch_rows: int | None = None,
                       forecast_limits: str | None = None,
                       continuous_batching: bool = False,
                       forecast_queue_limit: int | None = None,
                       forecast_precision: str | None = None,
                       forecast_execution: str | None = None,
                       *,
                       moirai_forecast_graph: bool | str = False,
                       timesfm_forecast_mode: str | None = None,
                       timesfm_forecast_shape: tuple[int, int, int] | None = None,
                       timesfm_eager_patch_stats: bool = False,
                       toto_forecast_graph: tuple[int, int, int] | str | None = None,
                       max_step_calls: int | None = None,
                       ) -> tuple[list[str], dict[str, str]]:
    selected = get_adapter(adapter)
    if selected.name == 'moirai2' and not moirai_forecast_graph:
        moirai_forecast_graph = moirai_graph_mode()
    if moirai_forecast_graph:
        if selected.name != 'moirai2' or backend != 'vtsfm':
            raise ValueError('--moirai-forecast-graph applies to Moirai through the vTSFM backend')
        if moirai_forecast_graph is True:
            moirai_forecast_graph = 'fixed'
        if moirai_forecast_graph in ('mixed', 'fused'):
            if continuous_batching or max_num_seqs not in (None, BATCHED_GRAPH_SLOTS) or forecast_batch_rows not in (
                    None, BATCHED_GRAPH_ROWS):
                raise ValueError(f'Moirai {moirai_forecast_graph} CUDA graphs require four slots, eight batch rows and no blocks')
            max_num_seqs, forecast_batch_rows = BATCHED_GRAPH_SLOTS, BATCHED_GRAPH_ROWS
        elif moirai_forecast_graph != 'fixed':
            raise ValueError('--moirai-forecast-graph requires fixed, mixed or fused')
        elif continuous_batching or forecast_batch_rows is not None or max_num_seqs not in (None, 1):
            raise ValueError('--moirai-forecast-graph requires one scheduled request without blocks or fusion')
    if toto_forecast_graph is None and selected.name == 'toto2':
        toto_forecast_graph = os.environ.get(GRAPH_SHAPE_ENV)
    toto_graph_shape = parse_graph_shape(toto_forecast_graph)
    if toto_graph_shape is not None:
        if selected.name != 'toto2' or backend != 'vtsfm':
            raise ValueError('--toto-forecast-graph applies to Toto through the vTSFM backend')
        if continuous_batching:
            raise ValueError('--toto-forecast-graph cannot be combined with --continuous-batching')
        if toto_graph_shape == 'fused':
            max_num_seqs = FUSED_GRAPH_SLOTS if max_num_seqs is None else max_num_seqs
            forecast_batch_rows = FUSED_GRAPH_ROWS if forecast_batch_rows is None else forecast_batch_rows
            if max_num_seqs != FUSED_GRAPH_SLOTS or forecast_batch_rows != FUSED_GRAPH_ROWS:
                raise ValueError('Toto fused CUDA graphs require four slots and a 16-row fusion limit')
    if timesfm_forecast_mode is not None:
        if timesfm_forecast_mode not in FORECAST_MODES:
            raise ValueError(f'--timesfm-forecast-mode must be one of {", ".join(FORECAST_MODES)}')
        if selected.name != 'timesfm25' or backend != 'vtsfm':
            raise ValueError('--timesfm-forecast-mode supports only TimesFM through the vtsfm backend')
        if continuous_batching:
            raise ValueError('--timesfm-forecast-mode cannot be combined with --continuous-batching')
    fixed_shape = resolve_fixed_forecast_shape(timesfm_forecast_mode, timesfm_forecast_shape)
    if timesfm_forecast_mode is not None:
        max_num_seqs = 1 if max_num_seqs is None else max_num_seqs
        if fixed_shape == FUSED_GRAPH_SHAPE:
            if type(max_num_seqs) is not int or not 1 <= max_num_seqs <= FUSED_GRAPH_SHAPE[0]:
                raise ValueError('TimesFM forecast shape 4 2048 96 requires at most four scheduled requests')
        else:
            if forecast_batch_rows is not None:
                raise ValueError('--timesfm-forecast-mode cannot be combined with --forecast-batch-rows for this shape')
            if type(max_num_seqs) is not int or max_num_seqs != 1:
                raise ValueError('--timesfm-forecast-mode requires exactly one scheduled request (--max-num-seqs 1)')
    if forecast_precision is None:
        forecast_precision = os.environ.get(PRECISION_ENV)
    validate_precision(adapter, forecast_precision)
    if forecast_precision is not None and backend != 'vtsfm':
        raise ValueError('Experimental precision requires the vTSFM backend')
    if backend == 'vtsfm':
        plugin = 'vtsfm'
    elif backend in ('upstream', selected.upstream_io_plugin) and selected.upstream_io_plugin:
        plugin = selected.upstream_io_plugin
    else:
        raise ValueError(f'Backend {backend!r} is unavailable for adapter {adapter!r}')
    _check_address(host, port, benchmark)
    mode = execution_mode(forecast_execution)
    if timesfm_forecast_mode is not None:
        validate_fixed_forecast_execution(forecast_precision, mode)
    if timesfm_eager_patch_stats and (selected.name != 'timesfm25' or backend != 'vtsfm'):
        raise ValueError('--timesfm-eager-patch-stats supports only TimesFM through the vtsfm backend')
    if toto_graph_shape is not None:
        validate_graph_execution(forecast_precision, mode)
        forecast_precision = 'fp32'
    if mode == 'compile' and (selected.name == 'chronos2' or backend != 'vtsfm'):
        raise ValueError('Compiled forecasts support TimesFM, Toto and Moirai through vTSFM')
    if continuous_batching:
        if selected.name not in BLOCK_ADAPTERS or backend != 'vtsfm':
            raise ValueError('Forecast-block continuous batching supports TimesFM, Toto and Moirai through vTSFM')
        require_block_opt_in(selected.name)
        if selected.name == 'moirai2':
            if (mode != 'eager' or forecast_precision not in (None, 'fp32')
                    or os.environ.get(MOIRAI_ATTENTION_ENV, 'upstream') != 'upstream'
                    or os.environ.get(PREFILL_GROUP_STEPS_ENV, '0') != '0'):
                raise ValueError('Moirai block mode requires eager FP32 upstream attention without prefill grouping')
            forecast_precision = 'fp32'
        if selected.name == 'toto2':
            if (mode != 'eager' or forecast_precision not in (None, 'fp32')
                    or os.environ.get(PREFILL_GROUP_STEPS_ENV, '0') != '0'):
                raise ValueError('Toto block mode requires eager FP32 without prefill grouping')
            forecast_precision = 'fp32'
        max_num_seqs = 4 if max_num_seqs is None else max_num_seqs
        if type(max_num_seqs) is not int or max_num_seqs < 2:
            raise ValueError('Forecast-block continuous batching requires at least two scheduled slots')
        forecast_batch_rows = selected.admission_limits.max_execution_rows if forecast_batch_rows is None else forecast_batch_rows
        forecast_queue_limit = 16 if forecast_queue_limit is None else forecast_queue_limit
    environment = _environment(benchmark)
    # Resolve the flip layout from the same settings the worker will receive.
    environment.pop(FORECAST_BATCH_ROWS_ENV, None)
    environment.pop(CONTINUOUS_ENV, None)
    if timesfm_forecast_mode is not None:
        environment[FORECAST_MODE_ENV] = timesfm_forecast_mode
    if continuous_batching:
        environment[CONTINUOUS_ENV] = '1'
    if forecast_batch_rows is not None:
        environment[FORECAST_BATCH_ROWS_ENV] = str(forecast_batch_rows)
    if selected.name == 'moirai2' and continuous_batching:
        block_graph_enabled(MOIRAI_BLOCK_GRAPH_ENV, environment)
    else:
        environment.pop(MOIRAI_BLOCK_GRAPH_ENV, None)
    if selected.name != 'toto2' or not continuous_batching:
        environment.pop(TOTO_BLOCK_GRAPH_ENV, None)
    environment[EXECUTION_ENV] = mode
    if selected.name == 'moirai2':
        # Keep custom capacity profiles on their measured path unless the
        # caller explicitly selects another attention implementation.
        if moirai_forecast_graph:
            environment[MOIRAI_FORECAST_GRAPH_ENV] = '1' if moirai_forecast_graph == 'fixed' else moirai_forecast_graph
        elif forecast_limits is not None:
            environment.setdefault(MOIRAI_ATTENTION_ENV, 'upstream')
        environment[MOIRAI_ATTENTION_ENV], forecast_precision = resolve_attention_config(
            mode, forecast_precision, environment, continuous=continuous_batching)
    if selected.name == 'timesfm25':
        scope = timesfm_compile_scope(environment, mode, forecast_precision, continuous=continuous_batching)
        if timesfm_eager_patch_stats:
            environment[EAGER_PATCH_STATS_ENV] = '1'
        layout = timesfm_flip_layout(environment, forecast_precision, execution=mode)
        environment[TIMESFM_FLIP_LAYOUT_ENV] = layout
        if timesfm_eager_patch_stats:
            validate_eager_patch_stats(forecast_precision, mode, continuous=continuous_batching,
                                       graph=timesfm_forecast_mode is not None, scope=scope, layout=layout)
            forecast_precision = 'fp32'
        if scope != 'core':
            if timesfm_forecast_mode is not None:
                raise ValueError('TimesFM positioned forecasts require the standard whole-forecast serving path')
            forecast_precision = 'fp32'
        forecast_precision = forecast_precision or 'fp32'
    else:
        environment.pop(TIMESFM_COMPILE_SCOPE_ENV, None)
        environment.pop(TIMESFM_FLIP_LAYOUT_ENV, None)
    if selected.name == 'toto2':
        scaling_mode = toto_unit_scaling_mode(environment)
        if toto_graph_shape is not None and scaling_mode != GRAPH_SCALING_MODE:
            raise ValueError('Toto CUDA graphs require stride-aware scaling')
        if continuous_batching and block_graph_enabled(TOTO_BLOCK_GRAPH_ENV, environment):
            if scaling_mode != GRAPH_SCALING_MODE:
                raise ValueError('Toto block graph replay requires stride-aware unit scaling')
            environment[UNIT_SCALING_ENV] = GRAPH_SCALING_MODE
        if toto_compile_scope(environment, mode, forecast_precision) == 'whole':
            forecast_precision = 'fp32'
    else:
        environment.pop(UNIT_SCALING_ENV, None)
    if mode == 'compile':
        # Set before the child imports Torch/Triton, preserving native arithmetic.
        environment['TRITON_DEFAULT_FP_FUSION'] = '0'
    environment.pop(FORECAST_LIMITS_ENV, None)
    # An explicit CLI selection overrides the worker environment.
    environment.pop(PRECISION_ENV, None)
    if forecast_precision is not None:
        environment[PRECISION_ENV] = forecast_precision
        environment[TF32_OVERRIDE_ENV] = '1' if forecast_precision == 'tf32' else '0'
    environment['VLLM_PLUGINS'] = plugin
    environment['VTSFM_ADAPTER'] = selected.name
    # MRV2 does not support the plugin pooling task in the published releases.
    environment['VLLM_USE_V2_MODEL_RUNNER'] = '0'
    command = [str(Path(sys.executable).with_name('vllm')), 'serve', selected.model_id,
               '--revision', selected.model_revision, '--host', host, '--port', str(port),
               '--io-processor-plugin', plugin, *selected.vllm_args]
    if timesfm_forecast_mode is not None:
        environment[FORECAST_SHAPE_ENV] = ','.join(map(str, fixed_shape))
        environment[TF32_OVERRIDE_ENV] = '0'
        if timesfm_forecast_mode.startswith('paged-'):
            environment['TRITON_F32_DEFAULT'] = 'ieee'
        # The adapter owns its CUDA graph; keep the pinned vLLM bridge synchronous.
        command += ['--no-async-scheduling', '--served-model-name', selected.model_id]
    if toto_graph_shape is not None:
        environment[GRAPH_SHAPE_ENV] = 'fused' if toto_graph_shape == 'fused' else ','.join(map(str, toto_graph_shape))
        environment[UNIT_SCALING_ENV] = GRAPH_SCALING_MODE
    if moirai_forecast_graph or toto_graph_shape is not None:
        command += ['--no-async-scheduling']
    if max_num_seqs is not None:
        if type(max_num_seqs) is not int or max_num_seqs < 1:
            raise ValueError('max_num_seqs must be a positive integer')
        if selected.name == 'chronos2' and max_num_seqs != 1:
            raise ValueError('Concurrent forecast routing is enabled only for TimesFM, Toto, and Moirai')
        command[command.index('--max-num-seqs') + 1] = str(max_num_seqs)
    if forecast_batch_rows is not None:
        if selected.admission_limits is None or backend != 'vtsfm':
            raise ValueError('Forecast batching requires a vTSFM adapter with a numerical admission policy')
        if max_num_seqs is None or max_num_seqs < 2:
            raise ValueError('Forecast batching requires --max-num-seqs of at least 2')
        if type(forecast_batch_rows) is not int or not 2 <= forecast_batch_rows <= MAX_FORECAST_BATCH_ROWS:
            raise ValueError(f'--forecast-batch-rows must be between 2 and {MAX_FORECAST_BATCH_ROWS}')
    if continuous_batching:
        command[command.index('--worker-cls') + 1] = 'vtsfm.block_worker.ForecastBlockWorker'
        command += ['--scheduler-cls', 'vtsfm.continuous_scheduler.ForecastBlockScheduler',
                    '--enable-chunked-prefill', '--no-async-scheduling']
    if selected.admission_limits is not None:
        if forecast_limits is not None:
            environment[FORECAST_LIMITS_ENV] = Path(forecast_limits).read_text()
        limits = resolve_adapter_limits(selected, environment)
        if toto_graph_shape is not None:
            validate_graph_shape(toto_graph_shape, limits)
        if moirai_forecast_graph:
            validate_forecast_graph_admission(limits, moirai_forecast_graph)
        slots = int(command[command.index('--max-num-seqs') + 1])
        # The adapter owns this cost; its descriptor imports no model runtime.
        forecast_cost = resolve_cost(selected)
        if timesfm_forecast_mode is not None:
            validate_fixed_forecast_admission(limits, fixed_shape)
        limits.validate_launch(slots, forecast_cost(
            limits.max_request_rows, limits.max_context, limits.max_horizon))
        # Resolve a file once so frontend/worker see the exact same policy.
        environment[FORECAST_LIMITS_ENV] = json.dumps(asdict(limits), separators=(',', ':'))
    elif forecast_limits is not None:
        raise ValueError('--forecast-limits requires an adapter with a numerical admission policy')
    if forecast_queue_limit is not None:
        if selected.admission_limits is None or type(forecast_queue_limit) is not int or forecast_queue_limit < 1:
            raise ValueError('--forecast-queue-limit requires a numerical admission policy and a positive integer')
        command += ['--max-num-queued-reqs', str(forecast_queue_limit)]
    environment.pop(STEP_CALLS_ENV, None)
    if max_step_calls is not None:
        if (type(max_step_calls) is not int or max_step_calls < 1 or backend != 'vtsfm'
                or selected.admission_limits is None or continuous_batching):
            raise ValueError('--max-step-calls requires a positive integer and whole-forecast vTSFM serving')
        environment[STEP_CALLS_ENV] = str(max_step_calls)
        command += ['--scheduler-cls', 'vtsfm.continuous_scheduler.ForecastCallCapScheduler']
    if benchmark:
        environment['VLLM_SERVER_DEV_MODE'] = '1'
        command += ['--worker-extension-cls', 'vtsfm.benchmark_memory.MemoryMetrics']
    return command, environment


def build_native_command(host: str = '127.0.0.1', port: int = DEFAULT_PORT,
                         benchmark: bool = False, adapter: str = 'chronos2'
                         ) -> tuple[list[str], dict[str, str]]:
    selected = get_adapter(adapter)
    if selected.native_server_module is None:
        raise ValueError(f'Adapter {adapter!r} has no native comparator')
    _check_address(host, port, benchmark)
    environment = _environment(benchmark)
    environment['VLLM_PLUGINS'] = ''
    environment['VTSFM_ADAPTER'] = selected.name
    return ([sys.executable, '-m', 'uvicorn', f'{selected.native_server_module}:app',
             '--host', host, '--port', str(port), '--workers', '1',
             '--log-level', 'warning'], environment)


def doctor(cpu: bool = False, adapter: str = 'chronos2') -> tuple[dict, bool]:
    selected = get_adapter(adapter)
    packages = {}
    runtime_package = {'chronos2': 'chronos-forecasting', 'timesfm25': 'timesfm',
                       'toto2': 'toto-2', 'moirai2': 'uni2ts'}[selected.name]
    for name in ('vtsfm', 'numpy', 'requests', 'torch', 'vllm', 'transformers', runtime_package):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {'mode': 'cpu' if cpu else 'gpu', 'python': platform.python_version(),
              'reference_python': '3.12.12' if selected.name == 'toto2' else PYTHON_VERSION, 'packages': packages,
              'adapter': selected.name, 'model': selected.model_id,
              'model_revision': selected.model_revision}
    if cpu:
        result['ready'] = packages['vtsfm'] is not None
        return result, result['ready']
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        result['gpu'] = torch.cuda.get_device_name(0)
        result['cuda_runtime'] = torch.version.cuda
        result['cuda_test'] = (torch.ones(4, device='cuda') * 2).cpu().tolist()
        actual = {**packages, 'cuda_runtime': result['cuda_runtime']}
        mismatches = {name: {'expected': version, 'actual': actual[name]}
                      for name, version in serving_pins(selected.name).items()
                      if (actual[name] or '').split('+')[0] != version}
        result['version_mismatches'] = mismatches
        result['ready'] = not mismatches and packages[runtime_package] is not None
    except (ImportError, RuntimeError) as error:
        result.update(ready=False, error=str(error), hint='Run scripts/setup.sh on the Linux GPU host, or use doctor --cpu.')
    return result, result['ready']


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    serve = commands.add_parser('serve', help='Serve a numerical forecasting backend')
    serve.add_argument('--backend', choices=('vtsfm', 'upstream', 'chronos2', 'native'), default='vtsfm')
    serve.add_argument('--adapter', default='chronos2', help='Model adapter; use the adapters command to list support')
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--port', type=int, default=DEFAULT_PORT)
    serve.add_argument('--benchmark', action='store_true', help='Enable local benchmark-only diagnostics')
    serve.add_argument('--max-num-seqs', type=int,
                       help='Maximum scheduled forecast requests (default: 1)')
    serve.add_argument('--forecast-batch-rows', type=int,
                       help='Enable bounded whole-forecast batching with this fused series limit (2–16)')
    serve.add_argument('--forecast-limits', metavar='JSON_FILE',
                       help='Set numerical limits within the qualified ceiling using a JSON file')
    serve.add_argument('--continuous-batching', action='store_true',
                       help='Enable forecast-block scheduling for TimesFM, Toto or Moirai (default: 4 slots)')
    serve.add_argument('--max-step-calls', type=int,
                       help='Experimental (#153): most separate model calls in one whole-forecast step')
    serve.add_argument('--forecast-queue-limit', type=int,
                       help='Maximum numerical HTTP requests waiting/running (block default: 16; overflow: 503)')
    serve.add_argument('--moirai-forecast-graph', nargs='?', const='fixed', choices=('fixed', 'mixed', 'fused'),
                       help='Replay Moirai B5/C512/H96 (fixed), B2/4/6/8 C512/H1024 (mixed), '
                            'or B1–4 C2048/H96 (fused). Mixed and fused use four slots.')
    rows, context, horizon = FORECAST_GRAPH_SHAPE
    serve.add_argument('--timesfm-forecast-mode', choices=FORECAST_MODES,
                       help=f'Experimental TimesFM/vtsfm whole forecast (default: B{rows}/C{context}/H{horizon})')
    serve.add_argument('--timesfm-forecast-shape', nargs=3, type=int, metavar=('ROWS', 'CONTEXT', 'HORIZON'),
                       help='Dense modes also support 5 512 96 and 4 2048 96 (up to four scheduled requests)')
    serve.add_argument('--timesfm-eager-patch-stats', action='store_true',
                       help='Fuse TimesFM eager prefill statistics for selected H96 shapes on CUDA SM80')
    serve.add_argument('--toto-forecast-graph', nargs='+', metavar='SHAPE',
                       help='Set ROWS CONTEXT HORIZON for one Toto CUDA graph or fused for 1–4 rows at C2048/H96')
    serve.add_argument('--forecast-precision', choices=PRECISIONS,
                       help='Select FP32, TF32 matmuls, or native BF16')
    serve.add_argument('--forecast-execution', choices=EXECUTION_MODES,
                       help='Opt-in neural compilation (default: environment, otherwise eager)')
    serve.add_argument('--dry-run', action='store_true', help='Print a command without starting a server')
    diagnostic = commands.add_parser('doctor', help='Check the installed environment')
    diagnostic.add_argument('--cpu', action='store_true', help='Skip imports and checks of GPU dependencies')
    diagnostic.add_argument('--adapter', default='chronos2')
    commands.add_parser('adapters', help='List registered model adapters without loading model runtimes')
    args = parser.parse_args(argv)
    if args.action == 'adapters':
        print(json.dumps({'adapters': [asdict(adapter) for adapter in list_adapters()]}, indent=2))
        return 0
    if args.action == 'doctor':
        try:
            result, ready = doctor(args.cpu, args.adapter)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return 0 if ready else 1
    try:
        if args.toto_forecast_graph is not None:
            values = args.toto_forecast_graph
            args.toto_forecast_graph = 'fused' if values == ['fused'] else tuple(map(int, values))
        builder = build_native_command if args.backend == 'native' else build_vllm_command
        kwargs = {'host': args.host, 'port': args.port, 'benchmark': args.benchmark,
                  'adapter': args.adapter}
        if args.backend != 'native':
            kwargs['backend'] = args.backend
            kwargs['max_num_seqs'] = args.max_num_seqs
            kwargs['forecast_batch_rows'] = args.forecast_batch_rows
            kwargs['forecast_limits'] = args.forecast_limits
            kwargs['continuous_batching'] = args.continuous_batching
            kwargs['forecast_queue_limit'] = args.forecast_queue_limit
            kwargs['timesfm_forecast_mode'] = args.timesfm_forecast_mode
            kwargs['timesfm_forecast_shape'] = args.timesfm_forecast_shape
            kwargs['timesfm_eager_patch_stats'] = args.timesfm_eager_patch_stats
            kwargs['toto_forecast_graph'] = args.toto_forecast_graph
            if args.max_step_calls is not None:
                kwargs['max_step_calls'] = args.max_step_calls
            kwargs['moirai_forecast_graph'] = args.moirai_forecast_graph
            kwargs['forecast_precision'] = args.forecast_precision
            kwargs['forecast_execution'] = args.forecast_execution
        elif args.timesfm_forecast_shape is not None:
            raise ValueError('--timesfm-forecast-shape applies to the vLLM backend')
        elif args.moirai_forecast_graph:
            raise ValueError('--moirai-forecast-graph applies to the vLLM backend')
        elif args.toto_forecast_graph is not None:
            raise ValueError('--toto-forecast-graph applies to the vLLM backend')
        elif args.timesfm_forecast_mode is not None:
            raise ValueError('--timesfm-forecast-mode applies to the vLLM backend')
        elif args.timesfm_eager_patch_stats:
            raise ValueError('--timesfm-eager-patch-stats applies to the vLLM backend')
        elif args.max_num_seqs is not None:
            raise ValueError('--max-num-seqs applies to the vLLM backend')
        elif args.forecast_batch_rows is not None:
            raise ValueError('--forecast-batch-rows applies to the vLLM backend')
        elif args.forecast_limits is not None:
            raise ValueError('--forecast-limits applies to the vLLM backend')
        elif args.continuous_batching or args.forecast_queue_limit is not None:
            raise ValueError('Forecast-block and queue settings apply to the vLLM backend')
        elif args.forecast_precision is not None:
            raise ValueError('--forecast-precision applies to the vTSFM backend')
        elif args.max_step_calls is not None:
            raise ValueError('--max-step-calls applies to the vTSFM backend')
        elif args.forecast_execution == 'compile':
            raise ValueError('--forecast-execution compile applies to the vLLM backend')
        command, environment = builder(**kwargs)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.dry_run:
        keys = ('VTSFM_ADAPTER', 'VLLM_PLUGINS', 'VLLM_USE_V2_MODEL_RUNNER', 'VLLM_SERVER_DEV_MODE',
                'OMP_NUM_THREADS', 'HF_HUB_DISABLE_TELEMETRY', FORECAST_BATCH_ROWS_ENV, FORECAST_LIMITS_ENV,
                CONTINUOUS_ENV, STEP_CALLS_ENV, FORECAST_MODE_ENV, FORECAST_SHAPE_ENV, EAGER_PATCH_STATS_ENV,
                GRAPH_SHAPE_ENV, MOIRAI_FORECAST_GRAPH_ENV, UNIT_SCALING_ENV, PRECISION_ENV, TF32_OVERRIDE_ENV,
                EXECUTION_ENV, MOIRAI_ATTENTION_ENV, TIMESFM_COMPILE_SCOPE_ENV, TIMESFM_FLIP_LAYOUT_ENV,
                'TRITON_F32_DEFAULT', 'TRITON_DEFAULT_FP_FUSION')
        if args.continuous_batching:
            keys += (PREFILL_GROUP_STEPS_ENV,)
        if args.continuous_batching and args.adapter == 'moirai2':
            keys += (MOIRAI_BLOCKS_ENV, MOIRAI_BLOCK_GRAPH_ENV)
        if args.continuous_batching and args.adapter == 'toto2':
            keys += (TOTO_BLOCKS_ENV, TOTO_BLOCK_GRAPH_ENV)
        print(json.dumps({'command': command, 'environment': {
            key: environment[key] for key in keys if key in environment}}, indent=2))
        return 0
    dependency = 'torch' if args.backend == 'native' else 'vllm'
    if importlib.util.find_spec(dependency) is None:
        parser.error('Serving dependencies are missing; run scripts/setup.sh on the Linux GPU host.')
    os.execvpe(command[0], command, environment)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
