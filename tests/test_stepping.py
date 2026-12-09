"""Block planning preserves identities and bounds padded cache work."""

import importlib.util
from pathlib import Path
import subprocess
import sys
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace

import pytest

from vtsfm.stepping import BlockRequest, block_graph_enabled, plan_block_calls

CHECKOUT = Path(__file__).resolve().parents[1]


def request(identity, rows=1, bucket=('decode', 8), work=10):
    return BlockRequest(identity, rows, bucket, work)


def plan(requests, rows=8, work=100, fusion=8):
    return plan_block_calls(requests, max_rows=rows, max_work=work, fusion_rows=fusion)


def test_compatible_nonadjacent_slots_share_a_call_without_changing_identity():
    assert plan([request('a', 2), request('new', bucket=('prefill', 32)), request('b', 3)]) == (
        ('a', 'b'), ('new',))


def test_mixed_cache_capacity_charges_padding_instead_of_summing_own_work():
    # Own work totals 3*2+1*50=56, but a shared padded call costs4*50=200.
    assert plan([request('short', 3, work=2), request('long', 1, work=50)], work=100) == (
        ('short',), ('long',))


def test_row_cap_and_standalone_fusion_fallback_preserve_every_request():
    assert plan([request('a', 3), request('b', 3), request('large', 7), request('c', 1)],
                rows=8, work=100, fusion=4) == (('a',), ('b',), ('large',), ('c',))


def test_completion_cancellation_and_reordering_do_not_retain_planner_state():
    assert plan([request('a'), request('b')]) == (('a', 'b'),)
    assert plan([request('b'), request('c')]) == (('b', 'c'),)
    assert plan([request('c')]) == (('c',),)
    assert plan([]) == ()


@pytest.mark.parametrize('requests', [
    [request('a'), request('a')], [request('large', 9)], [request('costly', work=101)],
])
def test_invalid_duplicate_or_oversized_requests_fail_before_execution(requests):
    with pytest.raises(ValueError):
        plan(requests)


def test_import_does_not_load_a_model_runtime():
    subprocess.run([sys.executable, '-c', 'import sys; import vtsfm.stepping; '
                    'assert not {"torch","vllm","timesfm"}&sys.modules.keys()'], check=True)


def test_direct_launch_requires_the_block_bridge_and_supported_execution_mode():
    from vtsfm.stepping import validate_block_configuration

    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(scheduler_cls='vtsfm.continuous_scheduler.ForecastBlockScheduler',
                                         async_scheduling=False, enable_chunked_prefill=True),
        parallel_config=SimpleNamespace(worker_cls='vtsfm.block_worker.ForecastBlockWorker',
                                        tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
        model_config=SimpleNamespace(enforce_eager=True, runner_type='pooling'),
        use_v2_model_runner=False, speculative_config=None)
    validate_block_configuration(config)
    config.parallel_config.worker_cls = 'auto'
    with pytest.raises(ValueError, match='ForecastBlockWorker'):
        validate_block_configuration(config)
    config.parallel_config.worker_cls = 'vtsfm.block_worker.ForecastBlockWorker'
    config.scheduler_config.scheduler_cls = None
    with pytest.raises(ValueError, match='ForecastBlockScheduler'):
        validate_block_configuration(config)


@dataclass
class _FakeState:
    identity: str
    blocks: int
    rows: int = 1
    blocks_done: int = 0
    values: list = field(default_factory=list)

    @property
    def bucket(self):
        return ('prefill', 0) if not self.blocks_done else ('decode', self.blocks_done)


class _FakeStepper:
    """Deterministic resumable adapter; values fingerprint request/row/block."""

    def advance(self, states):
        assert len({state.bucket for state in states}) == 1
        for state in states:
            state.values.append(tuple((state.identity, row, state.blocks_done) for row in range(state.rows)))
            state.blocks_done += 1

    prefill = advance

    def complete(self, state):
        return state.blocks_done == state.blocks

    def finalize(self, state):
        assert self.complete(state)
        return tuple(state.values)

    def release(self, state):
        state.values.clear()


def test_resumable_adapter_late_arrival_completion_reordering_and_cancellation():
    adapter = _FakeStepper()
    active = {'a': _FakeState('a', 4, 2), 'e': _FakeState('e', 4), 'short': _FakeState('short', 1)}
    results, shared = {}, []

    def iteration(order):
        requests = [BlockRequest(key, active[key].rows, active[key].bucket, 10) for key in order]
        for group in plan_block_calls(requests, max_rows=4, max_work=40, fusion_rows=4):
            states = [active[key] for key in group]
            shared.append(group)
            adapter.advance(states)
            for key, state in zip(group, states):
                if adapter.complete(state):
                    results[key] = adapter.finalize(state)
                    adapter.release(state)
                    del active[key]

    iteration(('a', 'e', 'short'))
    assert 'short' in results and active['a'].blocks_done == 1
    active['later'] = _FakeState('later', 2)
    iteration(('later', 'e', 'a'))  # New prefill and an existing shared decode.
    assert ('e', 'a') in shared and active['a'].blocks_done == 2
    cancelled = active.pop('e')
    adapter.release(cancelled)
    adapter.release(cancelled)  # Cleanup is safe even when repeated.
    assert cancelled.values == []
    while active:
        iteration(tuple(reversed(active)))
    assert 'e' not in results and set(results) == {'a', 'short', 'later'}
    assert results['a'] == tuple(tuple(('a', row, block) for row in range(2)) for block in range(4))
    assert results['later'] == ((('later', 0, 0),), (('later', 0, 1),))


def test_moirai_forecast_markers_match_native_64_sample_rounds(monkeypatch):
    from vtsfm.stepping import forecast_blocks

    monkeypatch.setenv('VTSFM_ADAPTER', 'moirai2')
    monkeypatch.setenv('VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS', '1')
    assert [forecast_blocks(h) for h in (1, 64, 65, 96, 128, 129, 1024)] == [1, 1, 2, 2, 2, 3, 16]


def test_block_graph_enabled_validates_explicit_flags():
    flag = 'VTSFM_TEST_BLOCK_GRAPH'
    assert block_graph_enabled(flag, {}) is False
    assert block_graph_enabled(flag, {flag: '0'}) is False
    assert block_graph_enabled(flag, {flag: '1'}) is True
    for bad in ('', 'true', 'yes', '2'):
        with pytest.raises(ValueError, match=f'{flag} must be 0 or 1'):
            block_graph_enabled(flag, {flag: bad})


def _load_isolated(name, relative_path, package=None):
    full_name = f'{package}.{name}' if package is not None else name
    spec = importlib.util.spec_from_file_location(full_name, CHECKOUT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_block_graph_close_synchronizes_resets_and_is_idempotent(monkeypatch):
    torch_stub = SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda device: None))
    uni2ts_pos = SimpleNamespace(RotaryProjection=type('RotaryProjection', (), {}))
    monkeypatch.setitem(sys.modules, 'torch', torch_stub)
    monkeypatch.setitem(sys.modules, 'uni2ts', ModuleType('uni2ts'))
    monkeypatch.setitem(sys.modules, 'uni2ts.module', ModuleType('uni2ts.module'))
    monkeypatch.setitem(sys.modules, 'uni2ts.module.position', uni2ts_pos)

    moirai_bg = _load_isolated('test_moirai_bg', 'src/vtsfm/adapters/moirai2/block_graph.py')
    events = []
    owner = object.__new__(moirai_bg.RecursiveBlockGraph)
    owner.stream = SimpleNamespace(synchronize=lambda: events.append('sync'))
    owner.graph = SimpleNamespace(reset=lambda: events.append('reset'))
    owner.staging = [('buf', (slice(None),))]
    owner.output = object()
    owner.rotary_tables = (('cos', 'sin'),)
    owner.close()
    owner.close()
    assert events == ['sync', 'reset']
    assert owner.graph is None and owner.staging is None and owner.output is None and owner.rotary_tables is None

    toto_bg = _load_isolated('test_toto_bg', 'src/vtsfm/adapters/toto2/block_graph.py')
    toto_events = []
    toto_owner = object.__new__(toto_bg.TotoBlockGraph)
    toto_owner.caller = SimpleNamespace(synchronize=lambda: toto_events.append('sync-caller'))
    toto_owner.stream = SimpleNamespace(synchronize=lambda: toto_events.append('sync-stream'))
    toto_owner.prefill_graph = SimpleNamespace(reset=lambda: toto_events.append('reset-prefill'))
    toto_owner.continuation_graph = SimpleNamespace(reset=lambda: toto_events.append('reset-continuation'))
    toto_owner._static = object()
    toto_owner.close()
    toto_owner.close()
    assert toto_events == ['sync-caller', 'sync-stream', 'reset-continuation', 'reset-prefill']
    assert (toto_owner.prefill_graph is None and toto_owner.continuation_graph is None
            and toto_owner._static is None)


def test_stepper_close_releases_graph_reference_idempotently(monkeypatch):
    def inference_mode():
        return lambda fn: fn

    torch_stub = SimpleNamespace(inference_mode=inference_mode, Tensor=object)
    monkeypatch.setitem(sys.modules, 'torch', torch_stub)
    monkeypatch.setitem(sys.modules, 'uni2ts', ModuleType('uni2ts'))
    monkeypatch.setitem(sys.modules, 'uni2ts.model', ModuleType('uni2ts.model'))
    monkeypatch.setitem(sys.modules, 'uni2ts.model.moirai2', SimpleNamespace(Moirai2Forecast=object))
    monkeypatch.setitem(sys.modules, 'toto2', SimpleNamespace(Toto2Model=object))
    monkeypatch.setitem(sys.modules, 'toto2.model', SimpleNamespace(KVCache=object))
    monkeypatch.setitem(sys.modules, 'vtsfm.adapters.toto2.runtime', SimpleNamespace(_forecast_output=None))

    moirai_mod = _load_isolated('test_moirai_step', 'src/vtsfm/adapters/moirai2/stepping.py',
                                package='vtsfm.adapters.moirai2')
    toto_mod = _load_isolated('test_toto_step', 'src/vtsfm/adapters/toto2/stepping.py',
                              package='vtsfm.adapters.toto2')
    for cls in (moirai_mod.MoiraiStepper, toto_mod.TotoStepper):
        closed = []
        stepper = object.__new__(cls)
        stepper.block_graph = SimpleNamespace(close=lambda: closed.append(True))
        stepper.close()
        stepper.close()
        assert closed == [True] and stepper.block_graph is None

    # Validate TotoStepper.initialize context_lengths checks and training-mode graph bypass.
    toto_stepper = object.__new__(toto_mod.TotoStepper)
    param_device = 'cpu'
    toto_stepper.runtime = SimpleNamespace(
        model=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=param_device)]), training=True),
    )
    toto_stepper.graph_enabled = True
    toto_stepper.block_graph = None
    toto_stepper.graph_fallback_calls = 0
    torch_stub.float32 = 'float32'
    fake_context = SimpleNamespace(ndim=2, dtype='float32', device=param_device, shape=(2, 4))
    for bad_lengths in ((4,), (4, 0), (4, 5), (4, True)):
        with pytest.raises(ValueError, match='Toto block lengths'):
            toto_stepper.initialize(fake_context, 769, context_lengths=bad_lengths)

    decode_calls = []
    toto_stepper._decode_block = lambda decode, predicted: decode_calls.append((decode, predicted))
    toto_stepper._run_decode(SimpleNamespace(graph_eligible=True), 'decode-state', 0)
    assert decode_calls == [('decode-state', 0)]
    assert toto_stepper.block_graph is None and toto_stepper.graph_fallback_calls == 1


def _valid_block_vllm_config(**overrides):
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(scheduler_cls='vtsfm.continuous_scheduler.ForecastBlockScheduler',
                                         async_scheduling=False, enable_chunked_prefill=True),
        parallel_config=SimpleNamespace(worker_cls='vtsfm.block_worker.ForecastBlockWorker',
                                        tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
        model_config=SimpleNamespace(enforce_eager=True, runner_type='pooling', enable_sleep_mode=False),
        use_v2_model_runner=False, speculative_config=None,
        lora_config=None, weight_transfer_config=None,
    )
    for key, value in overrides.items():
        if key == 'enable_sleep_mode':
            config.model_config.enable_sleep_mode = value
        else:
            setattr(config, key, value)
    return config


@pytest.mark.parametrize('adapter,model_path,pkg,runtime_mod,runtime_cls,graph_env', [
    ('moirai2', 'src/vtsfm/adapters/moirai2/model.py', 'vtsfm.adapters.moirai2',
     'vtsfm.adapters.moirai2.runtime', 'MoiraiRuntime', 'VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH'),
    ('toto2', 'src/vtsfm/adapters/toto2/model.py', 'vtsfm.adapters.toto2',
     'vtsfm.adapters.toto2.runtime', 'TotoRuntime', 'VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH'),
])
def test_block_graph_model_guards_and_close_hook(monkeypatch, adapter, model_path, pkg,
                                                 runtime_mod, runtime_cls, graph_env):
    super_calls = []

    class _BaseForecastModel:
        def __init__(self, *, vllm_config, prefix=''):
            super_calls.append(vllm_config)
            raise RuntimeError('reached-super-init')

    registry = SimpleNamespace(register_processor=lambda *a, **kw: (lambda cls: cls))
    monkeypatch.setitem(sys.modules, 'vllm', ModuleType('vllm'))
    monkeypatch.setitem(sys.modules, 'vllm.multimodal', SimpleNamespace(MULTIMODAL_REGISTRY=registry))
    monkeypatch.setitem(sys.modules, 'vtsfm.adapters.multimodal', SimpleNamespace(
        ForecastInputBuilder=object, ForecastMultiModalProcessor=object, ForecastProcessingInfo=object))
    monkeypatch.setitem(sys.modules, 'vtsfm.adapters.pooling', SimpleNamespace(ForecastModel=_BaseForecastModel))
    monkeypatch.setitem(sys.modules, runtime_mod, SimpleNamespace(**{runtime_cls: object}))

    module = _load_isolated(f'test_{adapter}_model', model_path, package=pkg)
    cls = module.VTSFMMoiraiForForecasting if adapter == 'moirai2' else module.VTSFMTotoForForecasting

    monkeypatch.setenv('VTSFM_CONTINUOUS_BATCHING', '1')
    monkeypatch.delenv('VTSFM_TOTO_FORECAST_GRAPH_SHAPE', raising=False)
    monkeypatch.setenv(graph_env, 'true')
    with pytest.raises(ValueError, match=f'{graph_env} must be 0 or 1'):
        cls(vllm_config=_valid_block_vllm_config())
    assert not super_calls

    monkeypatch.setenv(graph_env, '1')
    for bad in ({'enable_sleep_mode': True}, {'lora_config': object()}, {'weight_transfer_config': object()}):
        with pytest.raises(ValueError, match='fixed weights and no sleep mode'):
            cls(vllm_config=_valid_block_vllm_config(**bad))
    assert not super_calls

    monkeypatch.setenv(graph_env, '0')
    with pytest.raises(RuntimeError, match='reached-super-init'):
        cls(vllm_config=_valid_block_vllm_config(enable_sleep_mode=True))
    assert len(super_calls) == 1

    # Verify close_fixed_forecast closes the block stepper (and whole-forecast graph on Toto).
    closed = []
    instance = object.__new__(cls)
    instance.stepper = SimpleNamespace(close=lambda: closed.append('stepper'))
    if adapter == 'toto2':
        instance.runtime = SimpleNamespace(fixed_forecast=SimpleNamespace(close=lambda: closed.append('fixed')))
        instance.close_fixed_forecast()
        assert closed == ['fixed', 'stepper']
        closed.clear()
        instance.runtime = SimpleNamespace(fixed_forecast=None)
        instance.close_fixed_forecast()
        assert closed == ['stepper']
    else:
        instance.close_fixed_forecast()
        assert closed == ['stepper']


def test_bench_toto_block_graph_stats_handles_other_block_steppers(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    module = _load_isolated('test_memory_metrics', 'src/vtsfm/benchmark_memory.py')
    worker = module.MemoryMetrics()

    for model, expected in (
        (SimpleNamespace(), {}),
        (SimpleNamespace(stepper=SimpleNamespace()), {}),
        (SimpleNamespace(stepper=SimpleNamespace(graph_snapshot=lambda: {'replays': 4})), {'replays': 4}),
    ):
        worker.model_runner = SimpleNamespace(get_model=lambda m=model: m)
        assert worker.bench_toto_block_graph_stats() == expected
