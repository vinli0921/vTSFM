"""Check forecast limits on the CPU before the worker runs a model.

Each adapter defines its work units. The byte limit covers the worker's
shared input and result tensors. Measure model weights, attention caches,
allocator reserves and temporary storage separately on the GPU.
"""

from dataclasses import dataclass, fields, replace
import json
from importlib import import_module
from typing import Iterable

from vtsfm.compilation import EXECUTION_ENV
from vtsfm.precision import PRECISION_ENV, TF32_OVERRIDE_ENV
from vtsfm.stepping import CONTINUOUS_ENV

FORECAST_LIMITS_ENV = 'VTSFM_FORECAST_LIMITS'


def resolve_cost(spec):
    """Load the adapter's CPU cost function from its descriptor."""
    path = spec.admission_cost
    if spec.admission_limits is None or not isinstance(path, str):
        raise ValueError(f'Adapter {spec.name!r} has no numerical admission policy')
    module, separator, name = path.partition(':')
    if not separator or not module or not name or ':' in name:
        raise ValueError(f'Invalid admission cost path for {spec.name!r}')
    cost = getattr(import_module(module), name)
    if not callable(cost):
        raise ValueError(f'Admission cost for {spec.name!r} must be callable')
    return cost


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')


@dataclass(frozen=True, slots=True)
class ForecastCost:
    """Estimated work and tensor sizes for one padded request."""

    rows: int
    context: int
    horizon: int
    work_units: int
    input_bytes: int
    output_bytes: int

    def __post_init__(self):
        for field in fields(self):
            _positive_integer(getattr(self, field.name), field.name)


def forward_resident_bytes(costs: Iterable[ForecastCost]) -> int:
    """Estimate the maximum shared memory for one worker forward pass.

    Count two input copies, three output copies, one padded output tensor
    and two metadata buffers per request. The padded tensor uses the largest
    row count, horizon and native quantile count across all slots. Derive
    the quantile count from the size of each FP32 output.
    """
    # Import here to avoid a cycle. Adapter discovery imports ForecastLimits.
    from .adapters.result_transport import MAX_METADATA_BYTES

    costs = tuple(costs)
    if not costs:
        return 0
    quantiles = []
    for cost in costs:
        if not isinstance(cost, ForecastCost):
            raise ValueError('Resident cost calculation requires ForecastCost values')
        count, remainder = divmod(cost.output_bytes, cost.rows * cost.horizon * 4)
        if not count or remainder:
            raise ValueError('Output byte count must match FP32 [rows, quantiles, horizon]')
        quantiles.append(count)
    packed = (len(costs) * max(cost.rows for cost in costs) * max(quantiles)
              * max(cost.horizon for cost in costs) * 4)
    # The result format has a 28-byte header and at most three alignment bytes.
    metadata = 2 * len(costs) * (MAX_METADATA_BYTES + 32)
    return (2 * sum(cost.input_bytes for cost in costs)
            + 3 * sum(cost.output_bytes for cost in costs) + packed + metadata)


@dataclass(frozen=True, slots=True)
class ForecastLimits:
    """Limits for one request, one model call and all scheduled slots."""

    max_request_rows: int
    max_context: int
    max_horizon: int
    max_execution_rows: int
    max_execution_work: int
    max_scheduled_requests: int
    max_forward_bytes: int

    def __post_init__(self):
        for field in fields(self):
            _positive_integer(getattr(self, field.name), field.name)

    def validate_request(self, cost: ForecastCost) -> None:
        """Check that the request can run alone before submitting it."""
        if not isinstance(cost, ForecastCost):
            raise ValueError('Request admission requires a ForecastCost')
        self.validate_request_rows(cost.rows)
        checks = (
            ('context', cost.context, self.max_context),
            ('horizon', cost.horizon, self.max_horizon),
            ('execution rows', cost.rows, self.max_execution_rows),
            ('execution work', cost.work_units, self.max_execution_work),
        )
        for name, actual, maximum in checks:
            if actual > maximum:
                raise ValueError(f'Forecast {name} {actual} exceeds limit {maximum}')

    def validate_request_rows(self, rows: int) -> None:
        """Check the row count before decoding the values."""
        if rows > self.max_request_rows:
            raise ValueError(f'Forecast request rows {rows} exceeds limit {self.max_request_rows}')

    def execution_row_cap(self, work_per_row: int) -> int:
        """Return the number of rows that fit both limits. Zero means none fit."""
        _positive_integer(work_per_row, 'work_per_row')
        return min(self.max_execution_rows, self.max_execution_work // work_per_row)

    def validate_launch(self, max_num_seqs: int, worst_request_cost: ForecastCost) -> None:
        """Check that all slots can hold the largest request at the same time.

        Check this at startup. A failure after scheduling can stop the V1 worker.
        The estimate can exceed the work limit for a single call. Each request
        must still pass validate_request.
        """
        _positive_integer(max_num_seqs, 'max_num_seqs')
        if max_num_seqs > self.max_scheduled_requests:
            raise ValueError(f'Forecast scheduled requests {max_num_seqs} exceeds limit '
                             f'{self.max_scheduled_requests}')
        resident = forward_resident_bytes([worst_request_cost] * max_num_seqs)
        if resident > self.max_forward_bytes:
            raise ValueError(f'Forecast resident bytes {resident} exceeds limit '
                             f'{self.max_forward_bytes}; reduce rows, context, horizon or slots')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate forecast limit: {key}')
        result[key] = value
    return result


def resolve_limits(defaults: ForecastLimits, encoded_json: str | None, *,
                   ceiling: ForecastLimits | None = None,
                   inactive_eager_fp32_ceiling: ForecastLimits | None = None,
                   wide_precisions: tuple[str, ...] = ('fp32',)) -> ForecastLimits:
    """Apply JSON overrides up to the limits for the selected mode."""
    if encoded_json is None:
        return defaults
    if not isinstance(encoded_json, str):
        raise ValueError('Forecast limits must be an encoded JSON object')
    try:
        overrides = json.loads(encoded_json, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError(f'Invalid forecast limits JSON: {exc}') from exc
    if not isinstance(overrides, dict):
        raise ValueError('Forecast limits must be a JSON object')
    names = {field.name for field in fields(defaults)}
    unknown = set(overrides) - names
    if unknown:
        raise ValueError(f'Unknown forecast limits: {", ".join(sorted(unknown))}')
    bounds = defaults if ceiling is None else ceiling
    for name, value in overrides.items():
        _positive_integer(value, name)
        maximum = getattr(bounds, name)
        if value > maximum:
            message = f'{name} {value} exceeds validated ceiling {maximum}'
            if (inactive_eager_fp32_ceiling is not None
                    and value <= getattr(inactive_eager_fp32_ceiling, name)):
                if wide_precisions == ('fp32',):
                    message += ('. Wider limits require eager FP32 whole forecasts with TF32 disabled. '
                                'Use --forecast-precision fp32 --forecast-execution eager.')
                else:
                    choices = ', '.join(wide_precisions)
                    message += (f'. Wider limits require eager whole forecasts at a measured precision '
                                f'({choices}). Use --forecast-precision {wide_precisions[0]} '
                                '--forecast-execution eager.')
            raise ValueError(message)
    return replace(defaults, **overrides)


def resolve_adapter_limits(spec, environment) -> ForecastLimits | None:
    """Select the same limits for the launcher, frontend and worker."""
    if spec is None or spec.admission_limits is None:
        return None
    ceiling = None
    precision = environment.get(PRECISION_ENV)
    # TF32 needs the override enabled; FP32 and BF16 need it disabled.
    tf32_override = '1' if precision == 'tf32' else '0'
    if (precision in spec.wide_admission_precisions
            and environment.get(EXECUTION_ENV, 'eager') == 'eager'
            and environment.get(TF32_OVERRIDE_ENV, tf32_override) == tf32_override
            and environment.get(CONTINUOUS_ENV) != '1'):
        ceiling = spec.eager_fp32_admission_ceiling
        if ceiling is not None and spec.name == 'timesfm25':
            from vtsfm.adapters.timesfm25.graph_config import FORECAST_MODE_ENV
            from vtsfm.adapters.timesfm25.patch_statistics_config import EAGER_PATCH_STATS_ENV
            from vtsfm.adapters.timesfm25.spec import COMPILE_SCOPE_ENV, FLIP_LAYOUT_ENV

            if (FORECAST_MODE_ENV in environment or environment.get(EAGER_PATCH_STATS_ENV) == '1'
                    or environment.get(COMPILE_SCOPE_ENV, 'core') != 'core'
                    or environment.get(FLIP_LAYOUT_ENV, 'split-linear') != 'split-linear'):
                ceiling = None
    inactive_ceiling = spec.eager_fp32_admission_ceiling if ceiling is None else None
    return resolve_limits(spec.admission_limits, environment.get(FORECAST_LIMITS_ENV),
                          ceiling=ceiling, inactive_eager_fp32_ceiling=inactive_ceiling,
                          wide_precisions=spec.wide_admission_precisions)
