"""Validate prepared inputs and results for the forecast worker.

The worker and CPU examples use the same array interface. The adapter
places tensors on the model device and applies its own normalization.
"""

from dataclasses import dataclass
from typing import Protocol, Sequence

from vtsfm.batching import BatchKey, BatchPlan, BatchRequest, _integer, _text


class TensorLike(Protocol):
    """Array operations that the shared checks require."""

    @property
    def shape(self) -> Sequence[int]: ...

    @property
    def dtype(self) -> object: ...

    def tolist(self) -> list: ...

    def __getitem__(self, index: slice) -> 'TensorLike': ...


def _dtype(tensor: TensorLike) -> str:
    return str(tensor.dtype).removeprefix('torch.')


def _device(tensor: TensorLike) -> str:
    # NumPy 1.x arrays have no device attribute.
    return str(getattr(tensor, 'device', 'cpu'))


@dataclass(frozen=True, slots=True)
class Workload:
    """Logical dimensions of one request.

    input_patches counts patches across all rows. forecast_blocks counts
    steps per row. Measure latency and peak memory separately.
    """

    rows: int
    context_points: int
    forecast_values: int
    input_patches: int | None
    forecast_blocks: int | None


@dataclass(frozen=True, slots=True)
class ExecutionCapabilities:
    """Limits and options for the prepared batch that an adapter accepts.

    A patch or block size can be None until the adapter loads the checkpoint.
    The execution options must match the batch key exactly.
    """

    max_context: int
    max_horizon: int
    quantiles: tuple[float, ...]
    supported_dtypes: tuple[str, ...] = ('float32',)
    execution_options: tuple[tuple[str, str], ...] = ()
    input_patch_size: int | None = None
    output_block_size: int | None = None
    supports_ragged_batching: bool = False
    supports_grouped_rows: bool = False
    supports_point_forecast: bool = True
    supports_block_stepping: bool = False

    def __post_init__(self):
        _integer(self.max_context, 'max_context')
        _integer(self.max_horizon, 'max_horizon')
        # Apply the same quantile and option rules to adapters and requests.
        key = BatchKey('capabilities', 'metadata', 'metadata', 1, 1,
                       self.quantiles, execution_options=self.execution_options)
        object.__setattr__(self, 'quantiles', key.quantile_levels)
        object.__setattr__(self, 'execution_options', key.execution_options)
        dtypes = tuple(self.supported_dtypes)
        if not dtypes:
            raise ValueError('supported_dtypes must not be empty')
        for dtype in dtypes:
            _text(dtype, 'dtype')
        object.__setattr__(self, 'supported_dtypes', dtypes)
        for name in ('input_patch_size', 'output_block_size'):
            if getattr(self, name) is not None:
                _integer(getattr(self, name), name)
        for name in ('supports_ragged_batching', 'supports_grouped_rows',
                     'supports_point_forecast', 'supports_block_stepping'):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f'{name} must be a bool')

    def validate_key(self, key: BatchKey) -> None:
        if not isinstance(key, BatchKey):
            raise TypeError('key must be a BatchKey')
        if key.context_length > self.max_context or key.prediction_length > self.max_horizon:
            raise ValueError('context or horizon exceeds adapter limits')
        if key.dtype not in self.supported_dtypes:
            raise ValueError(f'Unsupported execution dtype: {key.dtype}')
        if (not key.quantile_levels and not self.supports_point_forecast
                or any(q not in self.quantiles for q in key.quantile_levels)):
            raise ValueError('Unsupported output quantiles')
        if key.execution_options != self.execution_options:
            raise ValueError('Unsupported execution options')

    def workload(self, metadata: BatchRequest) -> Workload:
        key = metadata.key
        self.validate_key(key)
        rows = metadata.row_count
        patches = blocks = None
        if self.input_patch_size is not None:
            patches_per_row = (key.context_length + self.input_patch_size - 1) // self.input_patch_size
            patches = rows * patches_per_row
        if self.output_block_size is not None:
            blocks = (key.prediction_length + self.output_block_size - 1) // self.output_block_size
        return Workload(
            rows=rows,
            context_points=rows * key.context_length,
            forecast_values=rows * max(1, len(key.quantile_levels)) * key.prediction_length,
            input_patches=patches,
            forecast_blocks=blocks,
        )


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    """One request before the adapter normalizes the data or creates patches.

    context and observed_mask have shape [rows, padded context].
    Each length includes gaps in the right-aligned history. False marks
    padding or a missing value. Mask or replace these values before use.

    Put both tensors on the model device before construction. Validate once
    before decoding because observed_mask.tolist() synchronizes the GPU.
    The tensors remain mutable. Keep them unchanged until execution ends.
    """

    metadata: BatchRequest
    context: TensorLike
    context_lengths: tuple[int, ...]
    observed_mask: TensorLike
    item_ids: tuple[str | None, ...]
    capabilities: ExecutionCapabilities

    def __post_init__(self):
        if not isinstance(self.metadata, BatchRequest):
            raise TypeError('metadata must be a BatchRequest')
        if not isinstance(self.capabilities, ExecutionCapabilities):
            raise TypeError('capabilities must be ExecutionCapabilities')
        self.capabilities.validate_key(self.metadata.key)
        rows = self.metadata.row_count
        width = self.metadata.key.context_length
        if tuple(self.context.shape) != (rows, width):
            raise ValueError('context shape must be [prepared rows, context_length]')
        if _dtype(self.context) != self.metadata.key.dtype:
            raise ValueError('context dtype does not match the compatibility key')
        if tuple(self.observed_mask.shape) != (rows, width) or _dtype(self.observed_mask) != 'bool':
            raise ValueError('observed_mask must be bool with the context shape')
        if _device(self.context) != _device(self.observed_mask):
            raise ValueError('context and mask must share a device')
        lengths = tuple(self.context_lengths)
        items = tuple(self.item_ids)
        if len(lengths) != rows or len(items) != rows:
            raise ValueError('lengths and item IDs must align with prepared rows')
        for length, mask in zip(lengths, self.observed_mask.tolist()):
            _integer(length, 'context length')
            if length > width or any(mask[:width - length]) or not any(mask):
                raise ValueError('mask does not match the right-aligned history length')
        if any(item is not None and not isinstance(item, str) for item in items):
            raise TypeError('item IDs must be strings or None')
        if not self.capabilities.supports_grouped_rows and any(n != 1 for n in self.metadata.group_sizes):
            raise ValueError('adapter requires independent singleton row groups')
        if not self.capabilities.supports_ragged_batching and len(set(lengths)) > 1:
            raise ValueError('adapter has not validated ragged batching')
        object.__setattr__(self, 'context_lengths', lengths)
        object.__setattr__(self, 'item_ids', items)

    @property
    def workload(self) -> Workload:
        return self.capabilities.workload(self.metadata)


@dataclass(frozen=True, slots=True)
class PreparedBatch:
    """Each request occurs once in plan order.

    The adapter combines the tensors when it executes the batch.
    """

    plan: BatchPlan
    requests: tuple[PreparedRequest, ...]

    def __post_init__(self):
        if not isinstance(self.plan, BatchPlan):
            raise TypeError('plan must be a BatchPlan')
        requests = tuple(self.requests)
        if len(requests) != len(self.plan.request_slices):
            raise ValueError('requests must match every planned request slice')
        lengths = set()
        for request, part in zip(requests, self.plan.request_slices):
            if not isinstance(request, PreparedRequest):
                raise TypeError('requests must contain PreparedRequest objects')
            if request.metadata.key != self.plan.key:
                raise ValueError('request key does not match the batch key')
            if (request.metadata.request_id != part.request_id
                    or request.metadata.row_count != part.stop - part.start):
                raise ValueError('request identity/rows do not match the plan')
            if request.capabilities != requests[0].capabilities:
                raise ValueError('requests must use the same adapter capabilities')
            if _device(request.context) != _device(requests[0].context):
                raise ValueError('batch inputs must share a device')
            # A row count alone cannot detect a change in group boundaries.
            offset = part.start
            next_group = self.plan.group_ids[offset]
            for count in request.metadata.group_sizes:
                group = self.plan.group_ids[offset:offset + count]
                if group != (next_group,) * count:
                    raise ValueError('request groups do not match the plan')
                offset += count
                next_group += 1
            lengths.update(request.context_lengths)
        if not requests[0].capabilities.supports_ragged_batching and len(lengths) > 1:
            raise ValueError('adapter has not validated ragged batching')
        object.__setattr__(self, 'requests', requests)


@dataclass(frozen=True, slots=True)
class RequestForecast:
    """A view of one request's output. Item IDs can repeat or be absent."""

    request_id: str
    item_ids: tuple[str | None, ...]
    quantile_levels: tuple[float, ...]
    values: TensorLike


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Forecasts in plan order with shape [rows, requested quantiles, horizon].

    The adapter orders the channels as the key specifies. An empty quantile
    tuple requires one point forecast channel. Keep the result on the input
    device until serialization.
    """

    batch: PreparedBatch
    values: TensorLike

    def __post_init__(self):
        if not isinstance(self.batch, PreparedBatch):
            raise TypeError('batch must be a PreparedBatch')
        key = self.batch.plan.key
        expected = (len(self.batch.plan.group_ids), max(1, len(key.quantile_levels)),
                    key.prediction_length)
        if tuple(self.values.shape) != expected:
            raise ValueError(f'forecast shape must be {expected}, got {self.values.shape}')
        if _dtype(self.values) != key.dtype:
            raise ValueError('forecast dtype does not match the compatibility key')
        if _device(self.values) != _device(self.batch.requests[0].context):
            raise ValueError('forecasts must remain on the input/model device')

    def split(self) -> dict[str, RequestForecast]:
        """Return each request's rows and item IDs in their original order."""
        return {
            part.request_id: RequestForecast(
                part.request_id, request.item_ids,
                self.batch.plan.key.quantile_levels, self.values[part.start:part.stop],
            )
            for part, request in zip(self.batch.plan.request_slices, self.batch.requests)
        }


class ForecastExecutor(Protocol):
    """The worker calls this interface when requests share a forecast."""

    def execute(self, batch: PreparedBatch) -> ExecutionResult: ...
