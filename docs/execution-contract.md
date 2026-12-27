# Prepared forecast execution contract

The worker uses `vtsfm.execution` when two or more requests share a forecast.
The module checks metadata and tensor layouts without importing Torch, vLLM,
NumPy or a model package. The adapter combines the tensors and runs the model.

## Inputs, planning, and outputs

| Type | Purpose |
| --- | --- |
| `PreparedRequest` | Binds one `BatchRequest` to its context, mask, history lengths, item IDs and adapter capabilities. |
| `PreparedBatch` | Checks the requests against a `BatchPlan` in plan order. Each request occurs once. |
| `ForecastExecutor` | Defines the adapter call `execute(batch: PreparedBatch) -> ExecutionResult`. |
| `ExecutionResult` | Holds values of shape `[rows, quantiles, horizon]` in plan order. `split()` returns a `RequestForecast` view for each request ID. |

### Prepare the inputs

1. Put `context` and the boolean `observed_mask` on the model device.
   Give both tensors the shape `[rows, context_length]`.
2. Align each history to the right. Record its length in `context_lengths`.
   Include missing observations in this length. Exclude the left padding.
3. Set the mask to `False` for padding and missing values. Each row needs
   at least one observation.
4. Create the `PreparedRequest` before decoding. Keep the tensors unchanged
   until execution ends. The metadata is immutable, but the tensors can change.

For example, a row of width 4 and length 3 can have the mask
`[False, True, False, True]`. The first value is padding. The third value
is a gap in the history. The adapter must mask, replace or reject unobserved
values before it uses the data.

Validation calls `observed_mask.tolist()`. This call synchronizes a GPU mask
with the CPU. Do not repeat it in the decode loop.

### Route the outputs

Use a unique request ID for each invocation. Item IDs can repeat or be absent.
Keep each attention group within one request. Return one output row for each
input row in the same order, on the same device and with the same dtype.

The batch key specifies the channel order. An adapter that supports point
forecasts can use an empty quantile tuple and return one channel. For the
three adapters below, the serving worker requests all nine native quantiles.
The frontend then selects each client's quantiles.

## Compatibility and capabilities

`plan_batches()` groups consecutive requests with the same `BatchKey`.
The serving worker first collects each step's requests by key, so
interleaved shapes still reach the same plan.
The key contains the adapter, checkpoint and revision, padded context length,
horizon, quantiles, dtype and execution options. Each option has a unique
name and a string value. The key sorts the pairs by name. For example,
Toto specifies `(('decode_block_size', '768'),)`.

The planner starts a new call when the key changes or a limit would be
exceeded. It never divides a request. The worker runs a request separately
if it passes admission but exceeds the fusion limit.

| Adapter | Maximum context / horizon | Input patch / output block | Prepared input and output |
| --- | --- | --- | --- |
| TimesFM 2.5 | 8192 / 1024 | 32 / 128 | FP32 |
| Toto 2 | 8192 / 1024 | 32 / 768 | FP32 |
| Moirai 2.0 | 7168 / 1024 | 16 / 64 | FP32 |

Each adapter uses one independent group per row and supports quantiles
0.1 through 0.9 in steps of 0.1. Each supports forecast blocks.
[Moirai](continuous-batching.md#experimental-moirai-quantile-rounds) and
[Toto](continuous-batching.md#experimental-toto-decode-blocks) require
experimental settings for block scheduling. Chronos-2 uses a separate path.

### History lengths

The HTTP interface accepts unequal history lengths within one request.
The worker only combines requests when every row fills the context width.
The prepared interfaces have different rules.

- **TimesFM** requires equal lengths and finite observations after padding.
  Its outer normalization includes zero padding to the next 32-point patch.
  A wider context can change that normalization. Multiple requests require
  `split-linear`. Each projection uses one request's original row count
  for each sign. If any request fails the [whole-forecast shape check](timesfm-full-graph.md#serving-with-strict-native-parity),
  the ordinary decoder runs each request separately with two sign passes.
- **Toto** requires equal history lengths. It removes excess left padding
  and replaces masked values with zero. Each row has one variate so that
  attention cannot mix independent series. The native decoder manages the
  KV cache and uses the median forecast for continuation.
- **Moirai** accepts different lengths. It distinguishes padding from gaps
  and rejects gaps because this path omits native causal mean imputation.
  FP32, BF16 and TF32 group rows by true length. After the first
  64 points, the decoder continues all nine quantile trajectories.

### Work and memory limits

`PreparedRequest.workload` counts rows, context points and forecast values.
It also counts patches and blocks when the adapter specifies their sizes.
These counts cannot predict latency or peak memory.

The launcher resolves the adapter's CPU cost function from `admission_cost`
and checks `admission_limits`. The frontend and worker use the same policy
for direct and offline calls. The cost includes padding and model-specific
recursion. See [numerical admission](numerical-admission.md) for the A100
measurements and reproduction commands.

Moirai passes the constructor frame to Lightning explicitly. This prevents
a reference cycle that can retain request tensors until garbage collection.
The lifetime test disables cyclic garbage collection to detect this fault.

## CPU example

Run this example from the repository root with the CPU environment installed.
`examples/fake_adapter.py` uses NumPy to repeat the final observation.
The example is available only in the checkout.

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
import numpy as np
from examples.fake_adapter import LastValueAdapter
from vtsfm.batching import BatchKey, BatchRequest, plan_batches
from vtsfm.execution import ExecutionCapabilities, PreparedBatch, PreparedRequest

key = BatchKey('fake', 'fake/checkpoint', 'revision', 4, 2, (0.5,))
capabilities = ExecutionCapabilities(8, 8, (0.5,))

def prepare(request_id, rows):
    context = np.array(rows, dtype=np.float32)
    count = len(rows)
    return PreparedRequest(
        BatchRequest(request_id, key, (1,) * count), context,
        (4,) * count, np.ones(context.shape, dtype=bool),
        tuple(f'item-{i}' for i in range(count)), capabilities)

requests = (
    prepare('first', [[1, 2, 3, 4], [5, 6, 7, 8]]),
    prepare('second', [[9, 10, 11, 12]]),
)
plan, = plan_batches([r.metadata for r in requests], max_rows=3, max_requests=2)
result = LastValueAdapter().execute(PreparedBatch(plan, requests)).split()
assert result['first'].values[:, 0, :].tolist() == [[4, 4], [8, 8]]
assert result['second'].values[:, 0, :].tolist() == [[12, 12]]
print(plan.group_ids)  # (0, 1, 2)
PY
```

Run the contract tests with the following command.

```bash
.venv/bin/python -m pytest tests/test_execution.py tests/test_batching.py -q
```

These tests check planning and routing. Use the [model integration tests](model-integration.md)
to compare live forecasts with native inference.
