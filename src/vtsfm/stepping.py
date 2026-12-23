"""Plan forecast blocks on the CPU. Each adapter manages its own state."""

from dataclasses import dataclass
import os
from typing import Protocol, Sequence


CONTINUOUS_ENV = 'VTSFM_CONTINUOUS_BATCHING'
CONTINUOUS_TRACE_ENV = 'VTSFM_CONTINUOUS_TRACE'
# Whole-forecast steps: most separate model calls one scheduler step may need (#153).
STEP_CALLS_ENV = 'VTSFM_MAX_STEP_CALLS'
PREFILL_GROUP_STEPS_ENV = 'VTSFM_PREFILL_GROUP_STEPS'
MOIRAI_BLOCKS_ENV = 'VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS'
TOTO_BLOCKS_ENV = 'VTSFM_EXPERIMENTAL_TOTO_BLOCKS'


_EXPERIMENTAL_BLOCKS = {
    'moirai2': ('Moirai', MOIRAI_BLOCKS_ENV),
    'toto2': ('Toto', TOTO_BLOCKS_ENV),
}
BLOCK_ADAPTERS = ('timesfm25', *_EXPERIMENTAL_BLOCKS)


def block_spec():
    from vtsfm.adapters import get_adapter

    name = os.environ.get('VTSFM_ADAPTER', 'timesfm25')
    if name not in BLOCK_ADAPTERS:
        raise ValueError(f'Forecast blocks are unsupported for {name}')
    require_block_opt_in(name)
    return get_adapter(name)


def require_block_opt_in(name):
    if name in _EXPERIMENTAL_BLOCKS:
        model, flag = _EXPERIMENTAL_BLOCKS[name]
        if os.environ.get(flag) != '1':
            raise ValueError(f'Experimental {model} block serving requires {flag}=1')


def block_graph_enabled(flag, environ=None):
    value = (os.environ if environ is None else environ).get(flag)
    if value not in (None, '0', '1'):
        raise ValueError(f'{flag} must be 0 or 1, got {value!r}')
    return value == '1'


def forecast_blocks(horizon):
    size = block_spec().execution_capabilities.output_block_size
    return (horizon + size - 1) // size


def validate_block_configuration(config):
    """Check the worker and scheduler before the model loads its weights."""
    scheduler = config.scheduler_config
    parallel = config.parallel_config
    if (parallel.worker_cls != 'vtsfm.block_worker.ForecastBlockWorker'
            or scheduler.scheduler_cls != 'vtsfm.continuous_scheduler.ForecastBlockScheduler'
            or scheduler.async_scheduling or not scheduler.enable_chunked_prefill
            or config.use_v2_model_runner or not config.model_config.enforce_eager
            or config.model_config.runner_type != 'pooling'
            or config.speculative_config is not None
            or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1):
        raise ValueError('Forecast block mode requires ForecastBlockWorker, ForecastBlockScheduler, '
                         'synchronous V1 pooling, chunked prefill and eager execution on one GPU')


class ResumableForecastAdapter(Protocol):
    """Each request keeps its own state on the model device.

    A state exposes rows, context_length, horizon, blocks_done, bucket,
    cache_position, cache_bytes, and tensor_bytes. Each call to prefill
    or advance updates each compatible state once. finalize returns an
    FP32 tensor of shape [series, native quantiles, horizon].
    release removes all tensor references for the request. Repeated
    calls to release are safe.
    """

    def initialize(self, context: object, horizon: int, *, context_lengths=None) -> object: ...
    def prefill(self, states: Sequence[object]) -> None: ...
    def advance(self, states: Sequence[object]) -> None: ...
    def complete(self, state: object) -> bool: ...
    def finalize(self, state: object) -> object: ...
    def release(self, state: object) -> None: ...
    def model_call_work(self, states: Sequence[object]) -> int: ...


@dataclass(frozen=True)
class BlockRequest:
    request_id: str
    rows: int
    bucket: tuple
    work_per_row: int

    def __post_init__(self):
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError('Block request ID must be nonempty')
        if any(type(value) is not int or value < 1 for value in (self.rows, self.work_per_row)):
            raise ValueError('Block rows and work must be positive integers')
        if not isinstance(self.bucket, tuple) or not self.bucket:
            raise ValueError('Block compatibility bucket must be a nonempty tuple')
        hash(self.bucket)


def plan_block_calls(requests, *, max_rows, max_work, fusion_rows):
    """Group compatible requests in arrival order within each bucket.

    Cache padding makes each row cost as much as the most expensive row.
    A request can exceed the fusion limit only if it runs alone and meets
    both execution limits.
    """
    for value in (max_rows, max_work, fusion_rows):
        if type(value) is not int or value < 1:
            raise ValueError('Block execution budgets must be positive integers')
    buckets = {}
    identities = set()
    for request in requests:
        if request.request_id in identities:
            raise ValueError('Duplicate block request ID')
        identities.add(request.request_id)
        if request.rows > max_rows or request.rows * request.work_per_row > max_work:
            raise ValueError('Block request cannot fit standalone execution')
        buckets.setdefault(request.bucket, []).append(request)
    row_limit = min(max_rows, fusion_rows)
    plans = []
    for bucket in buckets.values():
        group, rows, work_per_row = [], 0, 0
        for request in bucket:
            combined_rows = rows + request.rows
            combined_work = combined_rows * max(work_per_row, request.work_per_row)
            if group and (combined_rows > row_limit or combined_work > max_work):
                plans.append(tuple(group))
                group, rows, work_per_row = [], 0, 0
            group.append(request.request_id)
            rows += request.rows
            work_per_row = max(work_per_row, request.work_per_row)
        if group:
            plans.append(tuple(group))
    return tuple(plans)
