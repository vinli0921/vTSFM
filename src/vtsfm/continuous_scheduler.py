"""Schedule one forecast block per prompt marker with the vLLM V1 scheduler.

vLLM manages queues, slots, completion and cancellation. The prefill
hook limits each request to one block per step and checks capacity
before it admits new requests.
"""

import json
from itertools import islice
import os
import time

import vllm
from vllm.v1.core.sched.scheduler import Scheduler

from vtsfm.admission import FORECAST_LIMITS_ENV, forward_resident_bytes, resolve_cost, resolve_limits
from vtsfm.adapters.transport import decode_metadata
from vtsfm.config import FORECAST_BATCH_ROWS_ENV, MAX_FORECAST_BATCH_ROWS, VLLM_VERSION
from vtsfm.stepping import CONTINUOUS_TRACE_ENV, PREFILL_GROUP_STEPS_ENV, STEP_CALLS_ENV, block_spec


def _request_metadata(request):
    features = [feature for feature in request.mm_features if feature.modality == 'timeseries']
    if len(features) != 1 or features[0].data is None:
        raise ValueError('Each forecast must retain one numerical payload')
    return decode_metadata(features[0].data['request_metadata'].data)


def request_cost(request, forecast_cost):
    """Calculate the cost from CPU metadata without copying the context."""
    metadata = _request_metadata(request)
    return forecast_cost(len(metadata['item_ids']), max(metadata['context_lengths']), metadata['horizon'])


class ForecastTraceMixin:
    """Record optional CPU timestamps when the scheduler queues or selects requests.

    Each event uses one write and limits the number and length of IDs.
    The trace keeps no request state. When tracing is off, it reads neither
    the clock nor the request metadata.
    """

    def __init__(self, *args, **kwargs):
        if vllm.__version__ != VLLM_VERSION:
            raise ValueError(f'Forecast scheduler hooks require pinned vLLM {VLLM_VERSION}')
        self._forecast_trace_path = os.environ.get(CONTINUOUS_TRACE_ENV)
        super().__init__(*args, **kwargs)

    def _forecast_trace(self, event, timestamp_ns, requests, **details):
        requests = tuple(requests)
        selected = requests[:64]
        wire_ids = [_request_metadata(request)['request_id'] for request in selected]
        engine_ids = [request.request_id for request in selected]
        # Limit the trace size independently of the configured slot count.
        truncated = len(selected) != len(requests) or any(
            len(identity) > 256 for identity in (*wire_ids, *engine_ids))
        payload = (json.dumps({
            'event': event, 'timestamp_ns': timestamp_ns,
            'request_ids': [identity[:256] for identity in wire_ids],
            'engine_request_ids': [identity[:256] for identity in engine_ids],
            'request_count': len(requests), 'truncated': truncated,
            **details,
        }, separators=(',', ':'), ensure_ascii=True) + '\n').encode('utf-8')
        descriptor = os.open(self._forecast_trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            if os.write(descriptor, payload) != len(payload):
                raise OSError('Incomplete forecast scheduler trace write')
        finally:
            os.close(descriptor)

    def add_request(self, request):
        if not self._forecast_trace_path:
            return super().add_request(request)
        started = time.monotonic_ns()
        result = super().add_request(request)
        self._forecast_trace('enqueue', started, (request,))
        return result

    def schedule(self, throttle_prefills=False):
        if not self._forecast_trace_path:
            return super().schedule(throttle_prefills)
        started = time.monotonic_ns()
        result = super().schedule(throttle_prefills)
        self._forecast_trace('schedule', started,
            (self.requests[request_id] for request_id in result.num_scheduled_tokens))
        return result


class ForecastTracingScheduler(ForecastTraceMixin, Scheduler):
    """Unmodified whole-forecast scheduler with opt-in diagnostic timestamps."""


class ForecastCallCapScheduler(ForecastTraceMixin, Scheduler):
    """Whole-forecast scheduling that bounds the separate model calls in one step.

    A whole-forecast step returns every result only after its last model call,
    so a step of many distinct shapes delays its first request by all the others
    (#153). This scheduler stops admitting waiting requests, in queue order, once
    the step would need more than VTSFM_MAX_STEP_CALLS separate calls. Requests
    that share a call under the worker's grouping and fusion rules still join.
    The count is an estimate: a group larger than its row cap can still split.
    """

    def __init__(self, *args, **kwargs):
        from vtsfm.adapters import get_adapter
        from vtsfm.adapters.execution_batch import context_fusion_enabled, horizon_fusion_enabled

        config = kwargs.get('vllm_config', args[0] if args else None)
        if config is None:
            raise ValueError('Forecast call caps require a vLLM configuration')
        if config.scheduler_config.policy != 'fcfs' or config.model_config.runner_type != 'pooling':
            raise ValueError('Forecast call caps require FCFS whole-forecast pooling')
        value = os.environ.get(STEP_CALLS_ENV, '')
        if not value.isdigit() or int(value) < 1:
            raise ValueError(f'{STEP_CALLS_ENV} must be a positive integer')
        self.max_step_calls = int(value)
        self.call_spec = get_adapter(os.environ.get('VTSFM_ADAPTER', 'chronos2'))
        self.call_rows = int(os.environ.get(FORECAST_BATCH_ROWS_ENV, '0'))
        self.call_fusion = dict(fuse_horizons=horizon_fusion_enabled(self.call_spec, os.environ),
                                fuse_contexts=context_fusion_enabled(self.call_spec, os.environ))
        self._step_calls = set()
        self._forecast_blocked_waiter = None
        super().__init__(*args, **kwargs)

    def schedule(self, throttle_prefills=False):
        self._step_calls = set()
        self._forecast_blocked_waiter = None
        return super().schedule(throttle_prefills)

    def _call_key(self, request):
        from vtsfm.adapters.execution_batch import shape_key

        metadata = _request_metadata(request)
        key = None
        if self.call_rows:
            key = shape_key(self.call_spec, len(metadata['item_ids']), metadata['context_lengths'],
                            metadata['horizon'], self.call_rows, **self.call_fusion)
        return key if key is not None else ('alone', request.request_id)

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        num_new_tokens = super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
        if num_new_tokens <= 0 or any(active.request_id == request.request_id for active in self.running):
            return num_new_tokens
        # Keep queue order: once a request waits, later ones wait too.
        if self._forecast_blocked_waiter is not None:
            return 0
        key = self._call_key(request)
        if key not in self._step_calls and len(self._step_calls) >= self.max_step_calls:
            self._forecast_blocked_waiter = request.request_id
            return 0
        self._step_calls.add(key)
        return num_new_tokens


class ForecastBlockScheduler(ForecastTraceMixin, Scheduler):
    """Schedule forecast blocks in queue order and reserve space for active requests.

    The prefill hook returns zero to defer a request. It returns one to
    schedule the next block. The adapter defines how many points a block
    contains.
    """

    def __init__(self, *args, **kwargs):
        if vllm.__version__ != VLLM_VERSION:
            raise ValueError(f'Forecast blocks require pinned vLLM {VLLM_VERSION}')
        config = kwargs.get('vllm_config', args[0] if args else None)
        if config is None:
            raise ValueError('Forecast block scheduling requires a vLLM configuration')
        scheduler_config = config.scheduler_config
        parallel = config.parallel_config
        if (config.use_v2_model_runner or scheduler_config.async_scheduling
                or not config.model_config.enforce_eager
                or config.model_config.runner_type != 'pooling'
                or config.speculative_config is not None
                or parallel.tensor_parallel_size != 1
                or parallel.pipeline_parallel_size != 1
                or parallel.data_parallel_size != 1):
            raise ValueError('Forecast blocks require synchronous V1 pooling, chunked prefill, '
                             'eager execution and one GPU without speculation')
        if scheduler_config.policy != 'fcfs':
            raise ValueError('Forecast block admission currently requires FCFS scheduling')
        kv_cache_config = kwargs.get('kv_cache_config', args[1] if len(args) > 1 else None)
        if kv_cache_config is not None and kv_cache_config.kv_cache_groups:
            raise ValueError('Forecast blocks require adapter-owned KV state, without vLLM KV groups')
        # In vLLM 0.33, EngineCore disables chunked prefill for models that
        # manage their own KV cache. Restore the worker setting before the
        # scheduler reads it so each marker can advance one forecast block.
        scheduler_config.enable_chunked_prefill = True
        super().__init__(*args, **kwargs)
        spec = block_spec()
        self.forecast_cost = resolve_cost(spec)
        self.forecast_limits = resolve_limits(spec.admission_limits, os.environ.get(FORECAST_LIMITS_ENV))
        limits = self.forecast_limits
        limits.validate_launch(self.scheduler_config.max_num_seqs, self.forecast_cost(
            limits.max_request_rows, limits.max_context, limits.max_horizon))
        self._forecast_blocked_waiter = None
        try:
            self.prefill_group_steps = int(os.environ.get(PREFILL_GROUP_STEPS_ENV, '0'))
        except ValueError as error:
            raise ValueError(f'{PREFILL_GROUP_STEPS_ENV} must be 0, 1 or 2') from error
        if self.prefill_group_steps and spec.name != 'timesfm25':
            raise ValueError('Bounded prefill grouping is qualified only for TimesFM')
        if self.prefill_group_steps not in (0, 1, 2):
            raise ValueError(f'{PREFILL_GROUP_STEPS_ENV} must be 0, 1 or 2')
        self._forecast_group_waiter = None
        self._forecast_group_deadline = None
        self._forecast_group_released = False
        self._forecast_group_step = 0
        self._forecast_group_decodes = {}
        self.prefill_group_rows = limits.max_execution_rows
        if self.prefill_group_steps:
            fusion_rows = int(os.environ.get(FORECAST_BATCH_ROWS_ENV, '0'))
            if fusion_rows and not 2 <= fusion_rows <= MAX_FORECAST_BATCH_ROWS:
                raise ValueError('Forecast fusion rows must be between 2 and 16')
            self.prefill_group_rows = min(fusion_rows or limits.max_execution_rows,
                                          limits.max_execution_rows)

    def schedule(self, throttle_prefills=False):
        # If the oldest request cannot fit, defer later requests for this
        # step. Active forecasts can then free the space it needs.
        self._forecast_blocked_waiter = None
        if self.prefill_group_steps:
            self._forecast_group_step += 1
            self._forecast_group_decodes = {}
            oldest = next(iter(self.waiting), None)
            identity = oldest.request_id if oldest is not None else None
            if identity != self._forecast_group_waiter:
                if (self._forecast_group_deadline is not None and not self._forecast_group_released
                        and self._forecast_trace_path):
                    self._forecast_trace('prefill_group_release', time.monotonic_ns(), (),
                        waiter_engine_id=self._forecast_group_waiter,
                        step=self._forecast_group_step, deadline_step=self._forecast_group_deadline,
                        reason='cancelled_or_replaced')
                self._forecast_group_waiter = identity
                self._forecast_group_deadline = None
                self._forecast_group_released = False
        return super().schedule(throttle_prefills)

    def _fits_forecast_costs(self, costs):
        limits = self.forecast_limits
        return (sum(cost.rows for cost in costs) <= limits.max_execution_rows
                and sum(cost.work_units for cost in costs) <= limits.max_execution_work
                and forward_resident_bytes(costs) <= limits.max_forward_bytes)

    def _prefill_cohort_count(self, active_costs, queued_costs):
        """Count consecutive waiting requests that fit the slot and work limits."""
        costs, count, rows, work_per_row = list(active_costs), 0, 0, 0
        slots = self.scheduler_config.max_num_seqs - len(costs)
        for candidate in queued_costs[:slots]:
            if not self._fits_forecast_costs((*costs, candidate)):
                break
            combined_rows = rows + candidate.rows
            combined_work = max(work_per_row, candidate.work_units // candidate.rows)
            if count and (combined_rows > self.prefill_group_rows
                          or combined_rows * combined_work > self.forecast_limits.max_execution_work):
                break
            costs.append(candidate)
            count += 1
            rows, work_per_row = combined_rows, combined_work
            # A request above the fusion limit must run alone.
            if rows > self.prefill_group_rows:
                break
        return count

    def _group_prefill(self, request, candidate, active_costs):
        """Wait only if active decodes can finish soon enough to enlarge a group.

        Keep the queue in order. The oldest request keeps its original deadline
        even if the group changes. Never delay a single arrival or a request
        that needs only one block.
        """
        if request.request_id != self._forecast_group_waiter:
            return False
        step, deadline = self._forecast_group_step, self._forecast_group_deadline
        remaining = self._forecast_group_decodes
        finishing = {identity for identity, blocks in remaining.items()
                     if 0 < blocks <= self.prefill_group_steps}
        queued = []
        if deadline is None or step < deadline:
            if candidate.horizon > 128 and finishing:
                # Stop at the first incompatible request to preserve queue order.
                for waiter in islice(self.waiting, self.scheduler_config.max_num_seqs):
                    cost = request_cost(waiter, self.forecast_cost)
                    if cost.horizon <= 128:
                        queued.clear()  # Do not delay a short forecast.
                        break
                    if (cost.context + 31) // 32 != (candidate.context + 31) // 32:
                        break
                    queued.append(cost)
        current = self._prefill_cohort_count(active_costs, queued)
        future_costs = [cost for active, cost in zip(self.running, active_costs, strict=True)
                        if active.request_id not in finishing]
        future = self._prefill_cohort_count(future_costs, queued)
        if future > max(current, 1):
            if deadline is None:
                deadline = self._forecast_group_deadline = step + self.prefill_group_steps
            if self._forecast_trace_path:
                self._forecast_trace('prefill_group_hold', time.monotonic_ns(), (request,),
                    step=step, deadline_step=deadline, budget_steps=self.prefill_group_steps,
                    remaining_steps={identity[:256]: blocks for identity, blocks in remaining.items()},
                    finishing_request_ids=[identity[:256] for identity in sorted(finishing)],
                    current_cohort=current, future_cohort=future, reason='near_completion')
            return True
        if deadline is not None:
            # Do not give the same request another wait period.
            self._forecast_group_deadline = min(step, deadline)
            if self._forecast_trace_path and not self._forecast_group_released:
                self._forecast_trace('prefill_group_release', time.monotonic_ns(), (request,),
                    step=step, deadline_step=deadline,
                    reason='deadline' if step >= deadline else 'no_group_benefit')
            self._forecast_group_released = True
        return False

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        if num_new_tokens <= 0:
            return 0
        if any(active.request_id == request.request_id for active in self.running):
            if self.prefill_group_steps and num_computed_tokens > 0:
                self._forecast_group_decodes[request.request_id] = request.num_tokens - num_computed_tokens
            return 1
        if self._forecast_blocked_waiter is not None:
            return 0

        limits = self.forecast_limits
        candidate = request_cost(request, self.forecast_cost)
        # Direct engine calls can bypass the frontend checks.
        limits.validate_request(candidate)
        active_costs = [request_cost(active, self.forecast_cost) for active in self.running]
        costs = (*active_costs, candidate)
        if not self._fits_forecast_costs(costs):
            self._forecast_blocked_waiter = request.request_id
            return 0
        if self.prefill_group_steps and self._group_prefill(request, candidate, active_costs):
            self._forecast_blocked_waiter = request.request_id
            return 0
        return 1
