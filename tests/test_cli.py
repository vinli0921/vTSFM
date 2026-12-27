import json
import subprocess
import sys

import pytest


def test_benchmark_command_is_explicit_and_does_not_leak_env(monkeypatch):
    from vtsfm.cli import build_vllm_command
    monkeypatch.setenv('VLLM_PLUGINS', 'chronos2')
    command, environment = build_vllm_command(port=18200, benchmark=True)
    assert environment['VLLM_PLUGINS'] == 'vtsfm'
    assert environment['VLLM_SERVER_DEV_MODE'] == '1'
    assert command[command.index('--io-processor-plugin') + 1] == 'vtsfm'
    assert command[command.index('--port') + 1] == '18200'
    assert command[command.index('--worker-extension-cls') + 1] == 'vtsfm.benchmark_memory.MemoryMetrics'
    assert '--enforce-eager' in command


def test_regular_serving_disables_benchmark_rpc(monkeypatch):
    from vtsfm.cli import build_vllm_command
    monkeypatch.setenv('VLLM_SERVER_DEV_MODE', '1')
    command, environment = build_vllm_command(backend='chronos2')
    assert environment.get('VLLM_SERVER_DEV_MODE') != '1'
    assert environment['VLLM_PLUGINS'] == 'chronos2'
    assert '--worker-extension-cls' not in command


def test_dry_run_never_starts_a_server_or_prints_secrets(monkeypatch):
    monkeypatch.setenv('VTSFM_TEST_SECRET', 'do-not-print-me')
    process = subprocess.run([sys.executable, '-m', 'vtsfm.cli', 'serve', '--dry-run'],
                             check=True, capture_output=True, text=True)
    output = json.loads(process.stdout)
    assert output['environment']['VLLM_PLUGINS'] == 'vtsfm'
    assert 'do-not-print-me' not in process.stdout


@pytest.mark.parametrize('port', [0, 65536, True])
def test_command_rejects_invalid_ports(port):
    from vtsfm.cli import build_vllm_command
    with pytest.raises(ValueError):
        build_vllm_command(port=port)


def test_cpu_doctor_has_no_cuda_dependency():
    process = subprocess.run([sys.executable, '-m', 'vtsfm.cli', 'doctor', '--cpu'],
                             check=True, capture_output=True, text=True)
    assert json.loads(process.stdout)['mode'] == 'cpu'


def test_new_adapters_use_routing_worker_and_concurrency_is_opt_in(monkeypatch):
    from vtsfm.cli import build_vllm_command
    monkeypatch.setenv('VLLM_USE_V2_MODEL_RUNNER', '1')
    for adapter in ('timesfm25', 'toto2', 'moirai2'):
        default, _ = build_vllm_command(adapter=adapter)
        assert default[default.index('--max-num-seqs') + 1] == '1'
        command, environment = build_vllm_command(adapter=adapter, max_num_seqs=3)
        assert environment['VLLM_USE_V2_MODEL_RUNNER'] == '0'
        assert command[command.index('--worker-cls') + 1] == 'vtsfm.worker.ForecastWorker'
        assert command.count('--max-num-seqs') == 1
        assert command[command.index('--max-num-seqs') + 1] == '3'


@pytest.mark.parametrize('limit', [0, -1, True, 1.5])
def test_concurrency_limit_rejects_invalid_values(limit):
    from vtsfm.cli import build_vllm_command
    with pytest.raises(ValueError, match='positive integer'):
        build_vllm_command(adapter='toto2', max_num_seqs=limit)


def test_chronos_keeps_single_request_baseline():
    from vtsfm.cli import build_vllm_command
    with pytest.raises(ValueError, match='only for'):
        build_vllm_command(adapter='chronos2', max_num_seqs=3)


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2', 'moirai2'])
def test_forecast_batching_is_opt_in_and_requires_worker_slots(monkeypatch, adapter):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv('VTSFM_FORECAST_BATCH_ROWS', '8')
    _, normal = build_vllm_command(adapter=adapter, max_num_seqs=4)
    assert 'VTSFM_FORECAST_BATCH_ROWS' not in normal
    _, enabled = build_vllm_command(adapter=adapter, max_num_seqs=4, forecast_batch_rows=8)
    assert enabled['VTSFM_FORECAST_BATCH_ROWS'] == '8'
    with pytest.raises(ValueError, match='--max-num-seqs'):
        build_vllm_command(adapter=adapter, forecast_batch_rows=8)
    with pytest.raises(ValueError, match='2 and 16'):
        build_vllm_command(adapter=adapter, max_num_seqs=4, forecast_batch_rows=17)


def test_timesfm_limits_are_resolved_once_and_do_not_inherit_another_server(monkeypatch, tmp_path):
    from vtsfm.cli import build_vllm_command
    from vtsfm.admission import FORECAST_LIMITS_ENV

    monkeypatch.setenv(FORECAST_LIMITS_ENV, '{"max_request_rows":1}')
    _, normal = build_vllm_command(adapter='timesfm25')
    assert json.loads(normal[FORECAST_LIMITS_ENV])['max_request_rows'] == 16
    config = tmp_path / 'limits.json'
    config.write_text('{"max_request_rows":4,"max_execution_work":200}')
    _, enabled = build_vllm_command(adapter='timesfm25', max_num_seqs=4,
                                    forecast_batch_rows=16, forecast_limits=str(config))
    resolved = json.loads(enabled[FORECAST_LIMITS_ENV])
    assert resolved['max_request_rows'] == 4 and resolved['max_execution_work'] == 200
    config.unlink()  # Workers consume resolved JSON, not a potentially changed file.
    assert json.loads(enabled[FORECAST_LIMITS_ENV]) == resolved
    _, other = build_vllm_command(adapter='chronos2')
    assert FORECAST_LIMITS_ENV not in other


def test_timesfm_rejects_unsafe_launch_before_starting_a_worker(tmp_path):
    from vtsfm.cli import build_vllm_command

    with pytest.raises(ValueError, match='scheduled requests'):
        build_vllm_command(adapter='timesfm25', max_num_seqs=5)
    config = tmp_path / 'limits.json'
    config.write_text('{"max_forward_bytes":1}')
    with pytest.raises(ValueError, match='resident bytes'):
        build_vllm_command(adapter='timesfm25', forecast_limits=str(config))
    config.write_text('{"max_request_rows":17}')
    with pytest.raises(ValueError, match='validated ceiling'):
        build_vllm_command(adapter='timesfm25', forecast_limits=str(config))
    with pytest.raises(ValueError, match='admission policy'):
        build_vllm_command(adapter='chronos2', forecast_limits=str(config))


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2', 'moirai2'])
def test_each_model_admits_only_its_own_resolved_envelope(adapter, monkeypatch, tmp_path):
    from vtsfm.adapters import get_adapter
    from vtsfm.admission import FORECAST_LIMITS_ENV
    from vtsfm.cli import build_vllm_command

    # A preceding server's policy must not change the new adapter's defaults.
    monkeypatch.setenv(FORECAST_LIMITS_ENV, '{"max_request_rows":1}')
    spec = get_adapter(adapter)
    assert spec.admission_limits is not None
    _, default = build_vllm_command(adapter=adapter)
    assert json.loads(default[FORECAST_LIMITS_ENV])['max_request_rows'] == spec.admission_limits.max_request_rows
    policy = tmp_path / 'policy.json'
    policy.write_text('{"max_request_rows":2}')
    command, env = build_vllm_command(adapter=adapter, max_num_seqs=4,
        forecast_batch_rows=4, forecast_limits=str(policy), forecast_queue_limit=8)
    assert json.loads(env[FORECAST_LIMITS_ENV])['max_request_rows'] == 2
    assert command[command.index('--max-num-queued-reqs') + 1] == '8'
    policy.unlink()
    assert json.loads(env[FORECAST_LIMITS_ENV])['max_request_rows'] == 2
    with pytest.raises(ValueError, match='scheduled requests'):
        build_vllm_command(adapter=adapter, max_num_seqs=spec.admission_limits.max_scheduled_requests + 1)


@pytest.mark.parametrize('adapter,max_rows', [('toto2', 16), ('moirai2', 8)])
def test_compile_bf16_keeps_the_adapter_admission_limits(adapter, max_rows, monkeypatch):
    from vtsfm.admission import FORECAST_LIMITS_ENV
    from vtsfm.cli import build_vllm_command

    monkeypatch.delenv('VTSFM_MOIRAI_ATTENTION', raising=False)
    options = dict(adapter=adapter, forecast_execution='compile', forecast_precision='bf16',
                   forecast_batch_rows=4, forecast_queue_limit=8)
    command, env = build_vllm_command(**options, max_num_seqs=4)
    policy = json.loads(env[FORECAST_LIMITS_ENV])
    assert (policy['max_request_rows'], policy['max_scheduled_requests']) == (max_rows, 4)
    assert (env['VTSFM_FORECAST_EXECUTION'], env['VTSFM_PRECISION']) == ('compile', 'bf16')
    assert command[command.index('--max-num-queued-reqs') + 1] == '8'
    with pytest.raises(ValueError, match='scheduled requests'):
        build_vllm_command(**options, max_num_seqs=5)


@pytest.mark.parametrize('adapter', ['toto2', 'moirai2'])
def test_wider_admission_is_explicit_and_eager_fp32_only(adapter, tmp_path, monkeypatch):
    from dataclasses import asdict
    from vtsfm.adapters import get_adapter
    from vtsfm.admission import FORECAST_LIMITS_ENV, resolve_adapter_limits
    from vtsfm.cli import build_vllm_command

    monkeypatch.delenv('VTSFM_MOIRAI_ATTENTION', raising=False)
    monkeypatch.delenv('VTSFM_PRECISION', raising=False)
    spec = get_adapter(adapter)
    wider = spec.eager_fp32_admission_ceiling
    limits = tmp_path / 'wide.json'
    limits.write_text(json.dumps(asdict(wider)))
    options = dict(adapter=adapter, max_num_seqs=16, forecast_execution='eager')
    with pytest.raises(ValueError, match='scheduled requests'):
        build_vllm_command(**options, forecast_precision='fp32')
    for precision in (None, 'bf16', 'tf32'):
        with pytest.raises(ValueError, match='Use --forecast-precision fp32 --forecast-execution eager'):
            build_vllm_command(**options, forecast_precision=precision, forecast_limits=limits)
    _, environment = build_vllm_command(**options, forecast_precision='fp32', forecast_limits=limits)
    assert json.loads(environment[FORECAST_LIMITS_ENV]) == asdict(wider)
    assert resolve_adapter_limits(spec, environment) == wider
    assert wider.max_request_rows == spec.admission_limits.max_request_rows

    limits.write_text(json.dumps({'max_scheduled_requests': 17}))
    with pytest.raises(ValueError, match='exceeds validated ceiling 4$'):
        build_vllm_command(**options, forecast_limits=limits)
    with pytest.raises(ValueError, match='exceeds validated ceiling 16$'):
        build_vllm_command(**options, forecast_precision='fp32', forecast_limits=limits)


@pytest.fixture
def wider_timesfm_profile(tmp_path, monkeypatch):
    from vtsfm.adapters.timesfm25.spec import COMPILE_SCOPE_ENV, FLIP_LAYOUT_ENV
    from vtsfm.precision import PRECISION_ENV

    for name in (PRECISION_ENV, COMPILE_SCOPE_ENV, FLIP_LAYOUT_ENV):
        monkeypatch.delenv(name, raising=False)
    profile = tmp_path / 'limits.json'
    profile.write_text(json.dumps({'max_scheduled_requests': 16, 'max_forward_bytes': 88_081_408}))
    return profile


def test_wider_timesfm_policy_is_only_for_eager_fp32_whole_forecasts(wider_timesfm_profile):
    from vtsfm.adapters import get_adapter
    from vtsfm.admission import FORECAST_LIMITS_ENV, resolve_adapter_limits
    from vtsfm.cli import build_vllm_command

    options = dict(adapter='timesfm25', max_num_seqs=16, forecast_batch_rows=16,
                   forecast_limits=wider_timesfm_profile, forecast_precision='fp32', forecast_execution='eager')
    command, environment = build_vllm_command(**options)
    assert command[command.index('--max-num-seqs') + 1] == '16'
    assert json.loads(environment[FORECAST_LIMITS_ENV])['max_scheduled_requests'] == 16
    spec = get_adapter('timesfm25')
    assert resolve_adapter_limits(spec, environment) == spec.eager_fp32_admission_ceiling
    for unsupported in ({'continuous_batching': True},
                        {'forecast_precision': 'tf32'}, {'forecast_execution': 'compile'}):
        with pytest.raises(ValueError, match='max_scheduled_requests 16 exceeds validated ceiling 4'):
            build_vllm_command(**(options | unsupported))
    wider_timesfm_profile.write_text(json.dumps({'max_scheduled_requests': 17}))
    with pytest.raises(ValueError, match='max_scheduled_requests 17 exceeds validated ceiling 16'):
        build_vllm_command(**options)


@pytest.mark.parametrize('route_env, options', [
    ({'VTSFM_TIMESFM_COMPILE_SCOPE': 'positioned-eager'}, {}),
    ({'VTSFM_TIMESFM_FLIP_LAYOUT': 'split'}, {}),
    ({}, {'timesfm_forecast_mode': 'dense-graph', 'timesfm_forecast_shape': (4, 2048, 96),
          'forecast_precision': 'fp32'}),
    ({}, {'timesfm_eager_patch_stats': True}),
])
def test_wider_timesfm_policy_excludes_experimental_routes(wider_timesfm_profile, monkeypatch, route_env, options):
    from vtsfm.cli import build_vllm_command

    for name, value in route_env.items():
        monkeypatch.setenv(name, value)
    build_vllm_command(adapter='timesfm25', max_num_seqs=4, forecast_execution='eager', **options)
    with pytest.raises(ValueError, match='max_scheduled_requests 16 exceeds validated ceiling 4'):
        build_vllm_command(adapter='timesfm25', max_num_seqs=4, forecast_execution='eager',
                           forecast_limits=wider_timesfm_profile, **options)


def test_timesfm_dynamic_forecast_mode_keeps_the_eager_fp32_ceiling(wider_timesfm_profile):
    from vtsfm.adapters import get_adapter
    from vtsfm.admission import resolve_adapter_limits
    from vtsfm.cli import build_vllm_command

    # Replays match the eager forecast, so dense-dynamic serves the eager FP32 slots and rows.
    options = dict(adapter='timesfm25', max_num_seqs=16, forecast_batch_rows=16, forecast_execution='eager',
                   forecast_limits=wider_timesfm_profile, timesfm_forecast_mode='dense-dynamic')
    _, environment = build_vllm_command(**options, forecast_precision='fp32')
    spec = get_adapter('timesfm25')
    assert resolve_adapter_limits(spec, environment) == spec.eager_fp32_admission_ceiling
    with pytest.raises(ValueError):
        build_vllm_command(**options, forecast_precision='tf32')


@pytest.mark.parametrize('adapter', ['timesfm25', 'toto2', 'moirai2'])
def test_model_limits_dry_run_imports_no_runtime_packages(adapter):
    process = subprocess.run([sys.executable, '-c',
        'import sys; from vtsfm.cli import main; '
        f'main(["serve", "--adapter", "{adapter}", "--max-num-seqs", "4", '
        '"--forecast-batch-rows", "4", "--dry-run"]); '
        'assert not {"torch", "vllm", "timesfm", "toto2", "uni2ts"} & sys.modules.keys()'],
        check=True, capture_output=True, text=True)
    assert 'VTSFM_FORECAST_LIMITS' in json.loads(process.stdout)['environment']


def test_missing_limits_file_is_a_cli_error_without_runtime_imports(tmp_path):
    process = subprocess.run([sys.executable, '-m', 'vtsfm.cli', 'serve', '--adapter', 'timesfm25',
                              '--forecast-limits', str(tmp_path / 'missing.json'), '--dry-run'],
                             capture_output=True, text=True)
    assert process.returncode == 2
    assert 'No such file' in process.stderr and 'Traceback' not in process.stderr


def test_limits_are_visible_in_a_cpu_safe_dry_run():
    process = subprocess.run([sys.executable, '-m', 'vtsfm.cli', 'serve', '--adapter', 'timesfm25',
                              '--dry-run'], check=True, capture_output=True, text=True)
    limits = json.loads(json.loads(process.stdout)['environment']['VTSFM_FORECAST_LIMITS'])
    assert limits['max_scheduled_requests'] == 4 and limits['max_context'] == 8192


def test_continuous_dry_run_records_prefill_grouping(monkeypatch):
    monkeypatch.setenv('VTSFM_PREFILL_GROUP_STEPS', '1')
    command = [sys.executable, '-m', 'vtsfm.cli', 'serve', '--adapter', 'timesfm25', '--dry-run']
    whole = subprocess.run(command, check=True, capture_output=True, text=True)
    blocks = subprocess.run(command + ['--continuous-batching'], check=True, capture_output=True, text=True)
    assert 'VTSFM_PREFILL_GROUP_STEPS' not in json.loads(whole.stdout)['environment']
    assert json.loads(blocks.stdout)['environment']['VTSFM_PREFILL_GROUP_STEPS'] == '1'


def test_continuous_mode_selects_its_pinned_bridge_and_bounded_queue(monkeypatch):
    from vtsfm.cli import build_vllm_command

    command, environment = build_vllm_command(adapter='timesfm25', continuous_batching=True)
    assert environment['VTSFM_CONTINUOUS_BATCHING'] == '1'
    assert command[command.index('--worker-cls') + 1] == 'vtsfm.block_worker.ForecastBlockWorker'
    assert command[command.index('--scheduler-cls') + 1] == 'vtsfm.continuous_scheduler.ForecastBlockScheduler'
    assert command[command.index('--max-num-queued-reqs') + 1] == '16'
    assert command[command.index('--max-num-seqs') + 1] == '4'
    assert '--no-async-scheduling' in command and '--enable-chunked-prefill' in command
    monkeypatch.setenv('VTSFM_CONTINUOUS_BATCHING', '1')
    _, normal = build_vllm_command(adapter='timesfm25')
    assert 'VTSFM_CONTINUOUS_BATCHING' not in normal
    monkeypatch.delenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', raising=False)
    with pytest.raises(ValueError, match='VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS'):
        build_vllm_command(adapter='moirai2', continuous_batching=True)
    monkeypatch.setenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', '1')
    moirai, settings = build_vllm_command(adapter='moirai2', continuous_batching=True)
    assert settings['VTSFM_FORECAST_BATCH_ROWS'] == '8'
    assert settings['VTSFM_PRECISION'] == 'fp32' and settings['NVIDIA_TF32_OVERRIDE'] == '0'
    assert 'vtsfm.continuous_scheduler.ForecastBlockScheduler' in moirai
    with pytest.raises(ValueError, match='Moirai block mode'):
        build_vllm_command(adapter='moirai2', continuous_batching=True, forecast_precision='bf16')
    with pytest.raises(ValueError, match='positive integer'):
        build_vllm_command(adapter='timesfm25', forecast_queue_limit=0)


def test_toto_continuous_mode_is_opt_in_and_uses_native_block_markers(monkeypatch):
    from vtsfm.cli import build_vllm_command
    from vtsfm.stepping import forecast_blocks

    monkeypatch.setenv('VTSFM_ADAPTER', 'toto2')
    monkeypatch.delenv('VTSFM_EXPERIMENTAL_TOTO_BLOCKS', raising=False)
    with pytest.raises(ValueError, match='VTSFM_EXPERIMENTAL_TOTO_BLOCKS'):
        build_vllm_command(adapter='toto2', continuous_batching=True)
    with pytest.raises(ValueError, match='VTSFM_EXPERIMENTAL_TOTO_BLOCKS'):
        forecast_blocks(769)

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_TOTO_BLOCKS', '1')
    command, environment = build_vllm_command(adapter='toto2', continuous_batching=True)
    assert 'vtsfm.block_worker.ForecastBlockWorker' in command
    assert 'vtsfm.continuous_scheduler.ForecastBlockScheduler' in command
    assert environment['VTSFM_CONTINUOUS_BATCHING'] == '1'
    assert environment['VTSFM_PRECISION'] == 'fp32' and environment['NVIDIA_TF32_OVERRIDE'] == '0'
    assert json.loads(environment['VTSFM_FORECAST_LIMITS'])['max_execution_rows'] == 16
    assert [forecast_blocks(horizon) for horizon in (1, 767, 768, 769, 1024)] == [1, 1, 1, 2, 2]

    ordinary_command, ordinary_environment = build_vllm_command(adapter='toto2')
    assert 'vtsfm.block_worker.ForecastBlockWorker' not in ordinary_command
    assert 'VTSFM_CONTINUOUS_BATCHING' not in ordinary_environment


@pytest.mark.parametrize('options', [
    {'forecast_precision': 'bf16'},
    {'forecast_precision': 'tf32'},
    {'forecast_execution': 'compile'},
])
def test_toto_blocks_reject_unqualified_precision_or_compilation(monkeypatch, options):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_TOTO_BLOCKS', '1')
    with pytest.raises(ValueError, match='Toto block mode requires eager FP32'):
        build_vllm_command(adapter='toto2', continuous_batching=True, **options)


def test_toto_blocks_reject_prefill_grouping_and_whole_forecast_ceiling(monkeypatch, tmp_path):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_TOTO_BLOCKS', '1')
    monkeypatch.setenv('VTSFM_PREFILL_GROUP_STEPS', '1')
    with pytest.raises(ValueError, match='without prefill grouping'):
        build_vllm_command(adapter='toto2', continuous_batching=True)
    monkeypatch.delenv('VTSFM_PREFILL_GROUP_STEPS')
    limits = tmp_path / 'limits.json'
    limits.write_text('{"max_scheduled_requests": 8}')
    with pytest.raises(ValueError, match='exceeds validated ceiling 4'):
        build_vllm_command(adapter='toto2', continuous_batching=True, forecast_limits=str(limits))


@pytest.mark.parametrize('options', [
    {'forecast_precision': 'bf16'},
    {'forecast_precision': 'tf32'},
    {'forecast_execution': 'compile'},
])
def test_moirai_blocks_reject_unqualified_precision_or_compilation(monkeypatch, options):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', '1')
    monkeypatch.delenv('VTSFM_MOIRAI_ATTENTION', raising=False)
    monkeypatch.delenv('VTSFM_PREFILL_GROUP_STEPS', raising=False)
    with pytest.raises(ValueError, match='Moirai block mode'):
        build_vllm_command(adapter='moirai2', continuous_batching=True, **options)


def test_moirai_blocks_reject_univariate_attention_prefill_grouping_and_wider_ceiling(monkeypatch, tmp_path):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', '1')
    monkeypatch.setenv('VTSFM_MOIRAI_ATTENTION', 'univariate')
    monkeypatch.delenv('VTSFM_PREFILL_GROUP_STEPS', raising=False)
    with pytest.raises(ValueError, match='Moirai block mode'):
        build_vllm_command(adapter='moirai2', continuous_batching=True)
    monkeypatch.delenv('VTSFM_MOIRAI_ATTENTION')
    monkeypatch.setenv('VTSFM_PREFILL_GROUP_STEPS', '1')
    with pytest.raises(ValueError, match='without prefill grouping'):
        build_vllm_command(adapter='moirai2', continuous_batching=True)
    monkeypatch.delenv('VTSFM_PREFILL_GROUP_STEPS')
    limits = tmp_path / 'limits.json'
    limits.write_text('{"max_scheduled_requests": 8}')
    with pytest.raises(ValueError, match='exceeds validated ceiling 4'):
        build_vllm_command(adapter='moirai2', continuous_batching=True, forecast_limits=str(limits))
    limits.write_text('{"max_execution_rows": 16}')
    with pytest.raises(ValueError, match='exceeds validated ceiling 8'):
        build_vllm_command(adapter='moirai2', continuous_batching=True, forecast_limits=str(limits))


@pytest.mark.parametrize('graph', [None, '0', '1'])
def test_moirai_block_dry_run_shows_opt_ins_without_loading_runtime(monkeypatch, graph):
    monkeypatch.setenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', '1')
    monkeypatch.setenv('VTSFM_MOIRAI_ATTENTION', 'upstream')
    monkeypatch.delenv('VTSFM_PREFILL_GROUP_STEPS', raising=False)
    graph_key = 'VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH'
    if graph is None:
        monkeypatch.delenv(graph_key, raising=False)
    else:
        monkeypatch.setenv(graph_key, graph)
    script = '''
import sys
from vtsfm.cli import main
main(['serve', '--adapter', 'moirai2', '--continuous-batching',
      '--forecast-execution', 'eager', '--forecast-precision', 'fp32', '--dry-run'])
assert not {'torch', 'vllm', 'uni2ts'} & sys.modules.keys()
assert 'vtsfm.adapters.moirai2.stepping' not in sys.modules
'''
    process = subprocess.run([sys.executable, '-c', script], check=True, capture_output=True, text=True)
    environment = json.loads(process.stdout)['environment']
    assert environment['VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS'] == '1'
    assert environment.get(graph_key) == graph


@pytest.mark.parametrize('graph', [None, '0', '1'])
def test_toto_block_dry_run_shows_opt_ins_without_loading_runtime(monkeypatch, graph):
    monkeypatch.setenv('VTSFM_EXPERIMENTAL_TOTO_BLOCKS', '1')
    monkeypatch.delenv('VTSFM_PREFILL_GROUP_STEPS', raising=False)
    monkeypatch.delenv('VTSFM_TOTO_FAST_UNIT_SCALING', raising=False)
    monkeypatch.delenv('VTSFM_TOTO_FORECAST_GRAPH_SHAPE', raising=False)
    graph_key = 'VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH'
    if graph is None:
        monkeypatch.delenv(graph_key, raising=False)
    else:
        monkeypatch.setenv(graph_key, graph)
    script = '''
import sys
from vtsfm.cli import main
main(['serve', '--adapter', 'toto2', '--continuous-batching',
      '--forecast-execution', 'eager', '--forecast-precision', 'fp32', '--dry-run'])
assert not {'torch', 'vllm', 'toto2'} & sys.modules.keys()
assert 'vtsfm.adapters.toto2.stepping' not in sys.modules
'''
    process = subprocess.run([sys.executable, '-c', script], check=True, capture_output=True, text=True)
    environment = json.loads(process.stdout)['environment']
    assert environment['VTSFM_EXPERIMENTAL_TOTO_BLOCKS'] == '1'
    assert environment.get(graph_key) == graph
    assert environment.get('VTSFM_TOTO_FAST_UNIT_SCALING') == ('stride-aware' if graph == '1' else None)


def test_moirai_block_graph_flag_does_not_leak_outside_block_mode(monkeypatch):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', '1')
    monkeypatch.setenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH', '1')
    monkeypatch.setenv('VTSFM_EXPERIMENTAL_TOTO_BLOCKS', '1')
    monkeypatch.delenv('VTSFM_MOIRAI_ATTENTION', raising=False)
    monkeypatch.delenv('VTSFM_PREFILL_GROUP_STEPS', raising=False)
    _, continuous = build_vllm_command(adapter='moirai2', continuous_batching=True)
    assert continuous['VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH'] == '1'
    for kwargs in (
        {'adapter': 'moirai2'},
        {'adapter': 'toto2', 'continuous_batching': True},
        {'adapter': 'timesfm25', 'continuous_batching': True},
    ):
        _, environment = build_vllm_command(**kwargs)
        assert 'VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH' not in environment


@pytest.mark.parametrize('adapter,blocks_env,graph_env', [
    ('moirai2', 'VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', 'VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH'),
    ('toto2', 'VTSFM_EXPERIMENTAL_TOTO_BLOCKS', 'VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH'),
])
@pytest.mark.parametrize('value', ['true', 'yes', ''])
def test_block_graph_flags_reject_invalid_values(monkeypatch, adapter, blocks_env, graph_env, value):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(blocks_env, '1')
    monkeypatch.setenv(graph_env, value)
    monkeypatch.delenv('VTSFM_MOIRAI_ATTENTION', raising=False)
    monkeypatch.delenv('VTSFM_PREFILL_GROUP_STEPS', raising=False)
    monkeypatch.delenv('VTSFM_TOTO_FORECAST_GRAPH_SHAPE', raising=False)
    with pytest.raises(ValueError, match=f'{graph_env} must be 0 or 1'):
        build_vllm_command(adapter=adapter, continuous_batching=True)


@pytest.mark.parametrize('mode,triton_precision', [
    ('dense-graph', None), ('paged-graph', 'ieee'),
    ('dense-eager', None), ('paged-eager', 'ieee'),
])
def test_timesfm_forecast_modes_pin_single_request_and_precision(monkeypatch, mode, triton_precision):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv('VTSFM_TIMESFM_FORECAST_MODE', 'inherited-mode')
    monkeypatch.setenv('NVIDIA_TF32_OVERRIDE', '1')
    monkeypatch.delenv('TRITON_F32_DEFAULT', raising=False)
    command, environment = build_vllm_command(adapter='timesfm25', timesfm_forecast_mode=mode)
    assert environment['VTSFM_TIMESFM_FORECAST_MODE'] == mode
    assert environment['NVIDIA_TF32_OVERRIDE'] == '0'
    assert environment.get('TRITON_F32_DEFAULT') == triton_precision
    assert command[command.index('--max-num-seqs') + 1] == '1'
    assert command[command.index('--dtype') + 1] == 'float32'
    assert command[command.index('--worker-cls') + 1] == 'vtsfm.worker.ForecastWorker'
    assert command[command.index('--served-model-name') + 1] == 'google/timesfm-2.5-200m-pytorch'
    assert '--enforce-eager' in command and '--no-async-scheduling' in command
    assert 'VTSFM_CONTINUOUS_BATCHING' not in environment


def test_forecast_mode_never_leaks_into_an_unselected_launch(monkeypatch):
    from vtsfm.cli import build_native_command, build_vllm_command

    monkeypatch.setenv('VTSFM_TIMESFM_FORECAST_MODE', 'paged-graph')
    for builder, kwargs in ((build_vllm_command, {'adapter': 'timesfm25'}),
                            (build_vllm_command, {'adapter': 'toto2'}),
                            (build_native_command, {})):
        _, environment = builder(**kwargs)
        assert environment.get('VTSFM_TIMESFM_FORECAST_MODE') is None


@pytest.mark.parametrize('mode', ['', 'unknown', True])
def test_forecast_mode_rejects_unknown_execution_modes(mode):
    from vtsfm.cli import build_vllm_command

    with pytest.raises(ValueError, match='--timesfm-forecast-mode'):
        build_vllm_command(adapter='timesfm25', timesfm_forecast_mode=mode)


@pytest.mark.parametrize('settings,reason', [
    ({'adapter': 'toto2'}, 'TimesFM.*vtsfm'),
    ({'adapter': 'chronos2', 'backend': 'chronos2'}, 'TimesFM.*vtsfm'),
    ({'continuous_batching': True}, '--continuous-batching'),
    ({'forecast_batch_rows': 2}, '--forecast-batch-rows'),
    ({'max_num_seqs': 2}, 'exactly one scheduled request'),
    ({'max_num_seqs': True}, 'exactly one scheduled request'),
    ({'forecast_execution': 'compile'}, 'eager FP32'),
    ({'forecast_precision': 'tf32'}, 'eager FP32'),
])
def test_forecast_mode_rejects_incompatible_serving_paths(settings, reason):
    from vtsfm.cli import build_vllm_command

    with pytest.raises(ValueError, match=reason):
        build_vllm_command(**({'adapter': 'timesfm25', 'timesfm_forecast_mode': 'dense-graph'} | settings))


@pytest.mark.parametrize('name,value', [
    ('VTSFM_FORECAST_EXECUTION', 'compile'),
    ('VTSFM_PRECISION', 'tf32'),
])
def test_forecast_mode_rejects_inherited_compile_or_tf32(monkeypatch, name, value):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match='eager FP32'):
        build_vllm_command(adapter='timesfm25', timesfm_forecast_mode='paged-eager')


def test_forecast_mode_dry_run_is_cpu_safe_and_shows_experimental_settings(monkeypatch):
    monkeypatch.setenv('VTSFM_FORECAST_EXECUTION', 'compile')
    monkeypatch.setenv('VTSFM_PRECISION', 'tf32')
    script = '''
import sys
from vtsfm.cli import main
main(['serve', '--adapter', 'timesfm25', '--timesfm-forecast-mode', 'paged-graph',
      '--forecast-execution', 'eager', '--forecast-precision', 'fp32', '--dry-run'])
assert not any(name.split('.')[0] in ('torch', 'vllm', 'timesfm', 'triton') for name in sys.modules)
'''
    process = subprocess.run([sys.executable, '-c', script], check=True, capture_output=True, text=True)
    environment = json.loads(process.stdout)['environment']
    assert environment['VTSFM_TIMESFM_FORECAST_MODE'] == 'paged-graph'
    assert environment['VTSFM_FORECAST_EXECUTION'] == 'eager'
    assert environment['VTSFM_PRECISION'] == 'fp32'
    assert environment['NVIDIA_TF32_OVERRIDE'] == '0'
    assert environment['TRITON_F32_DEFAULT'] == 'ieee'


def test_native_cli_rejects_forecast_mode_instead_of_ignoring_it():
    process = subprocess.run([sys.executable, '-m', 'vtsfm.cli', 'serve', '--backend', 'native',
                              '--timesfm-forecast-mode', 'dense-graph', '--dry-run'],
                             capture_output=True, text=True)
    assert process.returncode == 2
    assert '--timesfm-forecast-mode applies to the vLLM backend' in process.stderr
    assert 'Traceback' not in process.stderr


def test_toto_block_graph_selects_capture_safe_unit_scaling(monkeypatch):
    from vtsfm.adapters.toto2.spec import BLOCK_GRAPH_ENV, UNIT_SCALING_ENV
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv('VTSFM_EXPERIMENTAL_TOTO_BLOCKS', '1')
    monkeypatch.setenv(BLOCK_GRAPH_ENV, '1')
    monkeypatch.delenv(UNIT_SCALING_ENV, raising=False)
    _, environment = build_vllm_command(adapter='toto2', continuous_batching=True)
    assert environment[UNIT_SCALING_ENV] == 'stride-aware'
    assert environment[BLOCK_GRAPH_ENV] == '1'
    _, whole = build_vllm_command(adapter='toto2')
    assert BLOCK_GRAPH_ENV not in whole
    for override in ('0', '1', 'native-layout'):
        monkeypatch.setenv(UNIT_SCALING_ENV, override)
        with pytest.raises(ValueError, match='requires stride-aware unit scaling'):
            build_vllm_command(adapter='toto2', continuous_batching=True)
    monkeypatch.setenv(UNIT_SCALING_ENV, 'stride_aware')
    with pytest.raises(ValueError, match=f'{UNIT_SCALING_ENV} must be one of'):
        build_vllm_command(adapter='toto2', continuous_batching=True)


def test_timesfm_eager_patch_stats_is_opt_in_and_cpu_safe(monkeypatch):
    from vtsfm.adapters.timesfm25.patch_statistics_config import EAGER_PATCH_STATS_ENV
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(EAGER_PATCH_STATS_ENV, '1')
    common = dict(adapter='timesfm25', max_num_seqs=4, forecast_batch_rows=16)
    _, default_env = build_vllm_command(**common)
    assert EAGER_PATCH_STATS_ENV not in default_env
    command, env = build_vllm_command(**common, timesfm_eager_patch_stats=True)
    assert env[EAGER_PATCH_STATS_ENV] == '1'
    assert env['VTSFM_PRECISION'] == 'fp32' and env['NVIDIA_TF32_OVERRIDE'] == '0'
    assert command[command.index('--max-num-seqs') + 1] == '4'
    assert env['VTSFM_FORECAST_BATCH_ROWS'] == '16'


@pytest.mark.parametrize('options', [
    {'adapter': 'toto2'}, {'forecast_execution': 'compile'},
    {'forecast_precision': 'tf32'}, {'continuous_batching': True},
    {'timesfm_forecast_mode': 'dense-graph'},
])
def test_timesfm_eager_patch_stats_reject_incompatible_options(options):
    from vtsfm.cli import build_vllm_command

    with pytest.raises(ValueError, match='patch.stat'):
        build_vllm_command(**({'adapter': 'timesfm25', 'timesfm_eager_patch_stats': True} | options))


@pytest.mark.parametrize('name,value', [
    ('VTSFM_TIMESFM_COMPILE_SCOPE', 'positioned-eager'),
    ('VTSFM_TIMESFM_FLIP_LAYOUT', 'split'),
])
def test_timesfm_eager_patch_stats_rejects_other_timesfm_routes(monkeypatch, name, value):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(name, value)
    build_vllm_command(adapter='timesfm25')
    with pytest.raises(ValueError, match='standard whole-forecast eager FP32 with split-linear'):
        build_vllm_command(adapter='timesfm25', timesfm_eager_patch_stats=True)


def test_timesfm_chiller_graph_selects_the_new_fixed_dense_geometry(monkeypatch):
    from vtsfm.cli import build_vllm_command
    from vtsfm.adapters.timesfm25.graph_config import FORECAST_SHAPE_ENV

    monkeypatch.setenv(FORECAST_SHAPE_ENV, 'inherited')
    for mode in ('dense-eager', 'dense-graph'):
        command, environment = build_vllm_command(
            adapter='timesfm25', timesfm_forecast_mode=mode, timesfm_forecast_shape=(5, 512, 96))
        assert environment[FORECAST_SHAPE_ENV] == '5,512,96'
        assert command[command.index('--max-num-seqs') + 1] == '1'
        assert '--no-async-scheduling' in command

    _, legacy = build_vllm_command(adapter='timesfm25', timesfm_forecast_mode='paged-graph')
    assert legacy[FORECAST_SHAPE_ENV] == '2,512,1024'
    _, normal = build_vllm_command(adapter='timesfm25')
    assert FORECAST_SHAPE_ENV not in normal


@pytest.mark.parametrize('mode,shape,reason', [
    (None, (5, 512, 96), 'requires --timesfm-forecast-mode'),
    ('paged-graph', (5, 512, 96), 'requires dense mode'),
    ('paged-graph', (4, 2048, 96), 'requires dense mode'),
    ('dense-graph', (5, 512, 97), 'Supported TimesFM forecast shapes'),
])
def test_timesfm_chiller_graph_rejects_other_modes_or_geometry(mode, shape, reason):
    from vtsfm.cli import build_vllm_command

    with pytest.raises(ValueError, match=reason):
        build_vllm_command(adapter='timesfm25', timesfm_forecast_mode=mode, timesfm_forecast_shape=shape)


@pytest.mark.parametrize('mode', ['dense-graph', 'dense-eager'])
def test_timesfm_w3_graph_preserves_four_slot_whole_forecast_batching(mode):
    from vtsfm.cli import build_vllm_command

    options = dict(adapter='timesfm25', timesfm_forecast_mode=mode,
                   timesfm_forecast_shape=(4, 2048, 96), forecast_batch_rows=16)
    command, environment = build_vllm_command(max_num_seqs=4, **options)
    assert environment['VTSFM_TIMESFM_FORECAST_SHAPE'] == '4,2048,96'
    assert environment['VTSFM_FORECAST_BATCH_ROWS'] == '16'
    assert command[command.index('--max-num-seqs') + 1] == '4'
    assert '--no-async-scheduling' in command
    with pytest.raises(ValueError, match='at most four'):
        build_vllm_command(max_num_seqs=5, **options)


def test_timesfm_w3_graph_accepts_univariate_requests_with_four_execution_rows(tmp_path):
    from vtsfm.cli import build_vllm_command

    limits = tmp_path / 'limits.json'
    limits.write_text(json.dumps({'max_request_rows': 1, 'max_execution_rows': 4}))
    _, environment = build_vllm_command(
        adapter='timesfm25', timesfm_forecast_mode='dense-graph', timesfm_forecast_shape=(4, 2048, 96),
        max_num_seqs=4, forecast_batch_rows=16, forecast_limits=str(limits))
    assert json.loads(environment['VTSFM_FORECAST_LIMITS'])['max_request_rows'] == 1


@pytest.mark.parametrize('overrides,reason', [
    ({'max_context': 1024}, 'context 2048 exceeds limit 1024'),
    ({'max_execution_rows': 3}, 'execution capacity for 4 rows'),
    ({'max_execution_work': 24576}, 'execution capacity for 4 rows'),
])
def test_timesfm_w3_graph_requires_capacity_for_the_full_capture(tmp_path, overrides, reason):
    from vtsfm.cli import build_vllm_command

    limits = tmp_path / 'limits.json'
    limits.write_text(json.dumps({'max_request_rows': 1, **overrides}))
    with pytest.raises(ValueError, match=reason):
        build_vllm_command(
            adapter='timesfm25', timesfm_forecast_mode='dense-graph', timesfm_forecast_shape=(4, 2048, 96),
            max_num_seqs=4, forecast_batch_rows=16, forecast_limits=str(limits))


def test_timesfm_chiller_graph_requires_the_fixed_request_row_count(tmp_path):
    from vtsfm.cli import build_vllm_command

    limits = tmp_path / 'limits.json'
    limits.write_text(json.dumps({'max_request_rows': 4}))
    with pytest.raises(ValueError, match='request rows 5 exceeds limit 4'):
        build_vllm_command(adapter='timesfm25', timesfm_forecast_mode='dense-graph',
                           timesfm_forecast_shape=(5, 512, 96), forecast_limits=str(limits))


@pytest.mark.parametrize('args, shape, slots', [
    (['fused'], 'fused', '4'),
    (['1', '2048', '96'], '1,2048,96', '1'),
])
def test_toto_graph_dry_run(monkeypatch, capsys, args, shape, slots):
    from vtsfm.adapters.toto2.graph_config import GRAPH_SHAPE_ENV
    from vtsfm.cli import main

    monkeypatch.setenv(GRAPH_SHAPE_ENV, '5,512,96')
    main(['serve', '--adapter', 'toto2', '--toto-forecast-graph', *args, '--dry-run'])
    result = json.loads(capsys.readouterr().out)
    command, env = result['command'], result['environment']
    assert command[command.index('--max-num-seqs') + 1] == slots
    assert env[GRAPH_SHAPE_ENV] == shape
    assert env.get('VTSFM_FORECAST_BATCH_ROWS') == ('16' if shape == 'fused' else None)
    assert '--no-async-scheduling' in command


@pytest.mark.parametrize('settings,reason', [
    ({'max_num_seqs': 1}, 'four slots'),
    ({'forecast_batch_rows': 4}, 'four slots'),
    ({'forecast_precision': 'tf32'}, 'eager FP32'),
    ({'continuous_batching': True}, 'continuous-batching'),
    ({'forecast_execution': 'compile'}, 'eager FP32'),
])
def test_toto_fused_graph_rejects_incompatible_settings(settings, reason):
    from vtsfm.cli import build_vllm_command

    with pytest.raises(ValueError, match=reason):
        build_vllm_command(adapter='toto2', toto_forecast_graph='fused', **settings)


def test_toto_fused_graph_checks_execution_capacity_for_single_row_requests(tmp_path, monkeypatch):
    from vtsfm.adapters.toto2.graph_config import GRAPH_SHAPE_ENV
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(GRAPH_SHAPE_ENV, 'fused')
    limits = tmp_path / 'limits.json'
    options = dict(adapter='toto2', max_num_seqs=4, forecast_batch_rows=16, forecast_limits=limits)
    limits.write_text(json.dumps({'max_request_rows': 1, 'max_execution_rows': 4}))
    _, env = build_vllm_command(**options)
    assert env[GRAPH_SHAPE_ENV] == 'fused'
    for override, reason in [
            ({'max_context': 2047}, 'context 2048'), ({'max_horizon': 95}, 'horizon 96'),
            ({'max_execution_rows': 3}, 'four execution rows'),
            ({'max_execution_work': 4 * 67**2 - 1}, 'four execution rows')]:
        limits.write_text(json.dumps({'max_request_rows': 1, **override}))
        with pytest.raises(ValueError, match=reason):
            build_vllm_command(**options)


def test_toto_graph_is_opt_in_and_configures_the_existing_worker(monkeypatch):
    from vtsfm.cli import build_vllm_command
    from vtsfm.adapters.toto2.graph_config import GRAPH_SHAPE_ENV
    from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV

    monkeypatch.delenv(GRAPH_SHAPE_ENV, raising=False)
    monkeypatch.delenv(UNIT_SCALING_ENV, raising=False)
    _, eager = build_vllm_command(adapter='toto2')
    assert GRAPH_SHAPE_ENV not in eager

    command, graph = build_vllm_command(adapter='toto2', toto_forecast_graph=(5, 512, 96))
    assert graph[GRAPH_SHAPE_ENV] == '5,512,96'
    assert graph[UNIT_SCALING_ENV] == 'stride-aware'
    assert graph['VTSFM_PRECISION'] == 'fp32' and graph['NVIDIA_TF32_OVERRIDE'] == '0'
    assert graph['VTSFM_FORECAST_EXECUTION'] == 'eager'
    assert '--enforce-eager' in command and '--no-async-scheduling' in command
    assert command[command.index('--worker-cls') + 1] == 'vtsfm.worker.ForecastWorker'

    monkeypatch.setenv(GRAPH_SHAPE_ENV, '5,512,96')
    _, inherited = build_vllm_command(adapter='toto2')
    _, timesfm = build_vllm_command(adapter='timesfm25')
    assert inherited[GRAPH_SHAPE_ENV] == '5,512,96'
    assert GRAPH_SHAPE_ENV not in timesfm
    with pytest.raises(ValueError, match='cannot be combined with --continuous-batching'):
        build_vllm_command(adapter='toto2', continuous_batching=True)


@pytest.mark.parametrize('shape', [None, (5, 512, 96)], ids=['eager', 'graph'])
def test_toto_cli_rejects_invalid_unit_scaling(monkeypatch, shape):
    from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(UNIT_SCALING_ENV, 'stride_aware')
    with pytest.raises(ValueError, match=UNIT_SCALING_ENV):
        build_vllm_command(adapter='toto2', toto_forecast_graph=shape)


@pytest.mark.parametrize('override', [None, 'stride-aware'])
def test_toto_graph_accepts_unset_or_stride_aware_scaling(monkeypatch, override):
    from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV
    from vtsfm.cli import build_vllm_command

    if override is None:
        monkeypatch.delenv(UNIT_SCALING_ENV, raising=False)
    else:
        monkeypatch.setenv(UNIT_SCALING_ENV, override)
    _, environment = build_vllm_command(adapter='toto2', toto_forecast_graph=(5, 512, 96))
    assert environment[UNIT_SCALING_ENV] == 'stride-aware'


@pytest.mark.parametrize('override', ['0', '1', 'native-layout'])
def test_toto_graph_rejects_incompatible_unit_scaling(monkeypatch, override):
    from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(UNIT_SCALING_ENV, override)
    with pytest.raises(ValueError, match='stride-aware scaling'):
        build_vllm_command(adapter='toto2', toto_forecast_graph=(5, 512, 96))


@pytest.mark.parametrize('adapter', ['chronos2', 'timesfm25', 'moirai2'])
def test_non_toto_adapters_drop_toto_unit_scaling_env(monkeypatch, adapter):
    from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(UNIT_SCALING_ENV, '0')
    _, environment = build_vllm_command(adapter=adapter)
    assert UNIT_SCALING_ENV not in environment


@pytest.mark.parametrize('settings, reason', [
    ({'adapter': 'moirai2'}, 'applies to Toto'),
    ({'continuous_batching': True}, 'cannot be combined with --continuous-batching'),
    ({'forecast_execution': 'compile'}, 'requires eager FP32'),
    ({'forecast_precision': 'bf16'}, 'requires eager FP32'),
    ({'toto_forecast_graph': (0, 512, 96)}, 'positive integers'),
    ({'toto_forecast_graph': (17, 512, 96)}, 'admission limits'),
    ({'toto_forecast_graph': (5, 8193, 96)}, 'admission limits'),
    ({'toto_forecast_graph': (5, 512, 1025)}, 'admission limits'),
])
def test_toto_graph_rejects_unqualified_configuration(settings, reason):
    from vtsfm.cli import build_vllm_command

    with pytest.raises(ValueError, match=reason):
        build_vllm_command(**({'adapter': 'toto2', 'toto_forecast_graph': (5, 512, 96)} | settings))


def test_toto_graph_preserves_its_admission_ceiling(tmp_path):
    from vtsfm.cli import build_vllm_command

    policy = tmp_path / 'limits.json'
    options = dict(adapter='toto2', forecast_precision='fp32', forecast_limits=policy)
    policy.write_text(json.dumps({'max_scheduled_requests': 5}))
    build_vllm_command(**options, max_num_seqs=5)
    with pytest.raises(ValueError, match='CUDA graphs require the default numerical admission ceiling'):
        build_vllm_command(**options, toto_forecast_graph=(5, 512, 96))

    policy.write_text(json.dumps({'max_context': 256}))
    build_vllm_command(**options, toto_forecast_graph=(5, 256, 96))
    with pytest.raises(ValueError, match='graph shape exceeds the numerical admission limits'):
        build_vllm_command(**options, toto_forecast_graph=(5, 512, 96))


def test_moirai_whole_graph_dry_run(monkeypatch, capsys):
    from vtsfm.adapters.moirai2.spec import FORECAST_GRAPH_ENV, MOIRAI_ATTENTION_ENV
    from vtsfm.cli import build_vllm_command, main

    monkeypatch.delenv(FORECAST_GRAPH_ENV, raising=False)
    _, default = build_vllm_command(adapter='moirai2')
    assert FORECAST_GRAPH_ENV not in default

    main(['serve', '--adapter', 'moirai2', '--moirai-forecast-graph', '--dry-run'])
    result = json.loads(capsys.readouterr().out)
    command, env = result['command'], result['environment']
    assert env[FORECAST_GRAPH_ENV] == '1'
    assert env[MOIRAI_ATTENTION_ENV] == 'univariate'
    assert env['VTSFM_PRECISION'] == 'fp32' and env['NVIDIA_TF32_OVERRIDE'] == '0'
    assert env['VTSFM_FORECAST_EXECUTION'] == 'eager'
    assert command[command.index('--max-num-seqs') + 1] == '1'
    assert '--no-async-scheduling' in command and '--enforce-eager' in command
    assert 'vtsfm.worker.ForecastWorker' in command


def test_moirai_whole_graph_environment_is_strict_and_adapter_specific(monkeypatch):
    from vtsfm.adapters.moirai2.spec import FORECAST_GRAPH_ENV, MOIRAI_ATTENTION_ENV, resolve_attention_config
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(FORECAST_GRAPH_ENV, '1')
    _, env = build_vllm_command(adapter='moirai2')
    assert env[FORECAST_GRAPH_ENV] == '1'
    _, other = build_vllm_command(adapter='toto2')
    assert FORECAST_GRAPH_ENV not in other
    with pytest.raises(ValueError, match='independent'):
        resolve_attention_config('eager', 'fp32', {FORECAST_GRAPH_ENV: '1', 'VTSFM_FORECAST_BATCH_ROWS': '5'})
    monkeypatch.setenv(MOIRAI_ATTENTION_ENV, 'upstream')
    with pytest.raises(ValueError, match='univariate'):
        build_vllm_command(adapter='moirai2')
    monkeypatch.setenv(FORECAST_GRAPH_ENV, 'true')
    with pytest.raises(ValueError, match=f'{FORECAST_GRAPH_ENV} must be 0 or 1 or mixed'):
        build_vllm_command(adapter='moirai2')


@pytest.mark.parametrize('settings, reason', [
    ({'adapter': 'toto2'}, 'applies to Moirai'),
    ({'backend': 'upstream'}, 'vTSFM backend'),
    ({'max_num_seqs': 2}, 'one scheduled request'),
    ({'forecast_batch_rows': 5}, 'without blocks or fusion'),
    ({'continuous_batching': True}, 'without blocks or fusion'),
    ({'forecast_execution': 'compile'}, 'eager FP32'),
    ({'forecast_precision': 'tf32'}, 'eager FP32'),
    ({'forecast_precision': 'bf16'}, 'eager FP32'),
])
def test_moirai_whole_graph_rejects_incompatible_modes(settings, reason):
    from vtsfm.cli import build_vllm_command

    with pytest.raises(ValueError, match=reason):
        build_vllm_command(**({'adapter': 'moirai2', 'moirai_forecast_graph': True} | settings))


def test_moirai_whole_graph_preserves_admission_limits(tmp_path):
    from vtsfm.cli import build_vllm_command

    policy = tmp_path / 'limits.json'
    options = dict(adapter='moirai2', moirai_forecast_graph=True, forecast_limits=policy)
    policy.write_text(json.dumps({'max_scheduled_requests': 5}))
    with pytest.raises(ValueError, match='default numerical admission ceiling'):
        build_vllm_command(**options)
    policy.write_text(json.dumps({'max_context': 256}))
    with pytest.raises(ValueError, match='context 512 exceeds limit'):
        build_vllm_command(**options)
    policy.write_text(json.dumps({'max_request_rows': 5, 'max_context': 512, 'max_horizon': 96}))
    build_vllm_command(**options)


@pytest.mark.parametrize('mode, attention', [
    ('mixed', 'univariate'), ('mixed', 'upstream'), ('fused', 'univariate'),
])
def test_moirai_batched_graph_dry_run(monkeypatch, capsys, mode, attention):
    from vtsfm.adapters.moirai2.spec import FORECAST_GRAPH_ENV, MOIRAI_ATTENTION_ENV
    from vtsfm.cli import main

    monkeypatch.setenv(MOIRAI_ATTENTION_ENV, attention)
    main(['serve', '--adapter', 'moirai2', '--moirai-forecast-graph', mode, '--dry-run'])
    result = json.loads(capsys.readouterr().out)
    command, env = result['command'], result['environment']
    assert command[command.index('--max-num-seqs') + 1] == '4'
    assert '--no-async-scheduling' in command and '--enforce-eager' in command
    assert env[FORECAST_GRAPH_ENV] == mode
    assert env['VTSFM_FORECAST_BATCH_ROWS'] == '8'
    assert env['VTSFM_PRECISION'] == 'fp32' and env['NVIDIA_TF32_OVERRIDE'] == '0'
    assert env[MOIRAI_ATTENTION_ENV] == attention


def test_moirai_mixed_graph_checks_all_capture_limits(monkeypatch, tmp_path):
    from vtsfm.adapters.moirai2.spec import FORECAST_GRAPH_ENV
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(FORECAST_GRAPH_ENV, 'mixed')
    _, env = build_vllm_command(adapter='moirai2')
    assert env[FORECAST_GRAPH_ENV] == 'mixed' and env['VTSFM_FORECAST_BATCH_ROWS'] == '8'
    policy = tmp_path / 'limits.json'
    policy.write_text(json.dumps({'max_horizon': 512}))
    with pytest.raises(ValueError, match='horizon 1024 exceeds limit'):
        build_vllm_command(adapter='moirai2', forecast_limits=policy)
    policy.write_text(json.dumps({'max_request_rows': 6}))
    with pytest.raises(ValueError, match='request rows 8 exceeds limit'):
        build_vllm_command(adapter='moirai2', forecast_limits=policy)


@pytest.mark.parametrize('settings', [
    {'max_num_seqs': 1}, {'forecast_batch_rows': 4}, {'continuous_batching': True},
    {'forecast_execution': 'compile'}, {'forecast_precision': 'tf32'}, {'forecast_precision': 'bf16'},
])
@pytest.mark.parametrize('mode', ['mixed', 'fused'])
def test_moirai_batched_graph_rejects_incompatible_modes(settings, mode):
    from vtsfm.cli import build_vllm_command

    with pytest.raises(ValueError, match=f'Moirai {mode} CUDA graphs'):
        build_vllm_command(adapter='moirai2', moirai_forecast_graph=mode, **settings)


def test_moirai_fused_graph_admits_singletons_and_checks_full_call(monkeypatch, tmp_path):
    from vtsfm.adapters.moirai2.admission import forecast_cost
    from vtsfm.adapters.moirai2.spec import FORECAST_GRAPH_ENV, MOIRAI_ATTENTION_ENV
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv(FORECAST_GRAPH_ENV, 'fused')
    monkeypatch.delenv(MOIRAI_ATTENTION_ENV, raising=False)
    policy = tmp_path / 'limits.json'
    limits = dict(max_request_rows=1, max_context=2048, max_horizon=96, max_execution_rows=4)
    policy.write_text(json.dumps(limits))
    _, env = build_vllm_command(adapter='moirai2', forecast_limits=policy)
    assert env[FORECAST_GRAPH_ENV] == 'fused' and env[MOIRAI_ATTENTION_ENV] == 'univariate'
    for reduction, reason in [
        ({'max_context': 2047}, 'context 2048'),
        ({'max_horizon': 95}, 'horizon 96'),
        ({'max_execution_rows': 3}, 'four execution rows'),
        ({'max_execution_work': forecast_cost(4, 2048, 96).work_units - 1}, 'four execution rows'),
    ]:
        policy.write_text(json.dumps(limits | reduction))
        with pytest.raises(ValueError, match=reason):
            build_vllm_command(adapter='moirai2', forecast_limits=policy)


def test_timesfm_startup_graph_list_is_checked_before_vllm_starts(monkeypatch):
    from vtsfm.cli import build_vllm_command

    monkeypatch.setenv('VTSFM_TIMESFM_FORECAST_GRAPH_WARM', '1x512x128,1+1x512x128')
    command, environment = build_vllm_command(adapter='timesfm25', timesfm_forecast_mode='dense-dynamic',
                                              max_num_seqs=4, forecast_batch_rows=4)
    assert environment['VTSFM_TIMESFM_FORECAST_GRAPH_WARM'] == '1x512x128,1+1x512x128'
    monkeypatch.setenv('VTSFM_TIMESFM_FORECAST_GRAPH_WARM', '1+1+1x512x128')
    with pytest.raises(ValueError, match='groups of 1, 2, 4, 8 or 16'):
        build_vllm_command(adapter='timesfm25', timesfm_forecast_mode='dense-dynamic',
                           max_num_seqs=4, forecast_batch_rows=4)
    monkeypatch.setenv('VTSFM_TIMESFM_FORECAST_GRAPH_WARM', '1x512x128')
    with pytest.raises(ValueError, match='requires VTSFM_TIMESFM_FORECAST_MODE=dense-dynamic'):
        build_vllm_command(adapter='timesfm25')


def test_timesfm_dynamic_forecast_mode_keeps_slots_and_takes_no_shape():
    from vtsfm.cli import build_vllm_command

    command, environment = build_vllm_command(adapter='timesfm25', timesfm_forecast_mode='dense-dynamic',
                                              max_num_seqs=4, forecast_batch_rows=4)
    assert environment['VTSFM_TIMESFM_FORECAST_MODE'] == 'dense-dynamic'
    assert 'VTSFM_TIMESFM_FORECAST_SHAPE' not in environment
    assert environment['NVIDIA_TF32_OVERRIDE'] == '0'
    assert command[command.index('--max-num-seqs') + 1] == '4' and '--no-async-scheduling' in command
    with pytest.raises(ValueError, match='takes no forecast shape'):
        build_vllm_command(adapter='timesfm25', timesfm_forecast_mode='dense-dynamic',
                           timesfm_forecast_shape=(2, 512, 1024))
