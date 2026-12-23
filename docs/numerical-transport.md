# Numerical request transport and output routing

TimesFM, Toto and Moirai send forecast requests through the raw multimodal
interface of vLLM 0.33.0. The launcher sets `VLLM_USE_V2_MODEL_RUNNER=0`
because Model Runner V2 does not support the `plugin` pooling task.
The plugin uses V1 on one GPU. Chronos-2 uses its upstream vLLM 0.16.0
integration.

## Why batched fields matter

Use batched fields for both the context and the request metadata. With
shared fields, vLLM groups consecutive items by value. The runner then
merges the groups with `dict.update`. Later values can overwrite earlier
requests. Increasing `max_num_seqs` alone cannot prevent this loss.

| Field | One request | Worker batch |
| --- | --- | --- |
| `context` | FP32 `[series, longest_history]` with NaN padding on the left | A `[requests, series, context]` tensor for equal shapes, or a list of 2-D tensors |
| `request_metadata` | A CPU uint8 vector of UTF-8 JSON bytes | A stack of equal-length vectors, or a list of vectors |

Each field starts in a list with one tensor. The parser reads one multimodal
item per forecast. vLLM batches the items and copies the contexts to the
worker device. The processor sets `keep_on_cpu=True` for metadata. The
worker can read it without copying the context back to the CPU.

Version 1 metadata contains the invocation ID, item IDs, history lengths,
horizon and requested quantiles. The processor appends a UUID to the external
ID or to `vtsfm` if the caller omits the ID. Two calls with the same
`X-Request-Id` therefore have distinct invocation IDs.

`decode_requests` checks the field layout, row counts, lengths and invocation
IDs. A transport batch can include requests that need separate model calls.

## Output routing

The scheduler can move requests between slots. Transport order can differ
from slot order, and the pooling metadata omits request IDs. The worker
uses the following procedure for whole forecasts.

1. After vLLM updates the batch, the `ForecastWorker` callback reads
   `input_batch.req_ids`. It finds each invocation ID in the cached
   `mm_features` for the corresponding slot.
2. `ForecastModel` matches each payload to one slot. It rejects missing,
   duplicate or unknown IDs.
3. The model runs each request separately or combines compatible requests
   when batching is enabled. It checks the device, dtype and shape
   `[series, native quantiles, horizon]` of each result.
4. The model pads the outputs in slot order. The resulting tensor has shape
   `[requests, maximum_series_count, native_quantiles, maximum_horizon]`.
5. `ForecastPooler` removes the padding for each slot and packs its forecast
   and metadata into a versioned uint8 vector. It consumes the routing
   metadata once, even if pooling fails.
6. The frontend reads the result, selects the requested quantiles and
   restores the item IDs. It keeps no pending request map.

The worker requires eager execution in vLLM. An adapter can still use its
own CUDA Graph. See [request lifecycle and offline forecasts](request-lifecycle.md)
for the result format, cancellation and `LLM.encode`.

## Current execution boundary

By default, the worker schedules one request at a time. To allow three
concurrent Toto requests without combining them, run this command.

```bash
./scripts/serve.sh --adapter toto2 --max-num-seqs 3 --port 8001
```

To let TimesFM combine compatible requests from four slots into calls of
up to eight rows, run this command.

```bash
./scripts/serve.sh --adapter timesfm25 --max-num-seqs 4 --forecast-batch-rows 8 --port 8001
```

All three adapters support whole-forecast batching. The worker groups the
scheduled requests that share a context width, horizon and execution
settings, even when other shapes are scheduled between them, and returns
each output in slot order. Unless `VTSFM_FUSE_CONTEXTS=1` is set, every row
must fill the context width. Clients
can request different quantiles because the model computes all native channels.

Experimental: `VTSFM_FUSE_HORIZONS=1` also lets
requests with the same context width but different horizons share a call
when their horizons end in the same output block (128 steps for TimesFM,
768 for Toto, 64 for Moirai). The call runs at the longest horizon and each
response keeps its own leading steps. A native A100 probe found the leading
steps of a longer forecast equal to the shorter forecast for TimesFM and
Toto in FP32 on synthetic inputs at context widths 128, 512 and 2048
(TimesFM exactly, Toto within 4e-5). Moirai feeds nine quantile paths back
in every 64-step round, so the difference between two call shapes grows by
about 3 to 5 times per round. In a native A100 check of single rows against
the same rows in calls of 2, 4 and 8, the first step outside the `1e-4`
gate was 219 on MetroPT windows and 197 on synthetic inputs. No step up to
192 left the gate. Moirai therefore fuses only blocks that end by step 192,
and longer blocks share a call only at equal horizons. Equal horizons past
step 192 can also leave the gate, with or without this option, whenever
requests share a call. That drift comes from shared linear layers rounding
differently at a larger batch ([#151](https://github.com/vinli0921/vTSFM/issues/151)).
Experimental: `VTSFM_MOIRAI_REQUEST_SPLIT=1` (eager FP32 only) runs the linear
layers of an equal-history shared call once per request. In a single L40S
probe it made equal-horizon shared calls of 2 to 8 requests bit-identical to
each request alone at horizon 1024 (9 of 9 cases), at 15 to 45% more time than
an unsplit shared call. The 192-step limit for mixed horizons stays with the
option on: a Moirai forecast changes when it runs past its own horizon. In that
probe each fused output matched its request run alone at the padded horizon,
but a 1000-step request run to 1024 differed from its own forecast by up to
3.7e-3 from step 482. `VTSFM_TOTO_REQUEST_SPLIT=1` (experimental, eager
only) applies the same split to Toto. In a single L40S probe it made
same-shape shared calls of 2 and 8 requests bit-identical to each request
alone in FP32, TF32 and BF16 (8 of 8 cases each), where unsplit TF32 calls
left the gate in 7 of 8 cases and BF16 in all 8
([#145](https://github.com/vinli0921/vTSFM/issues/145)); a TF32 call of 8
requests took 54 ms instead of 33 ms. In one short served L40S run of 300
same-shape TF32 requests on different windows, all 282 completed responses
matched native solo TF32 exactly with the split, against 238 parity failures
without it, at 80 instead of 101 requests per second. Horizon and context
fusion still require FP32. Served parity under load has to pass
before these become defaults. `VTSFM_FUSE_HORIZONS` requires FP32 with TF32 disabled, because fused BF16
and TF32 forecasts drift
([#145](https://github.com/vinli0921/vTSFM/issues/145)). With the option on,
the worker also sets strict FP32 matmuls itself after loading the model, so it
cannot inherit TF32 from the process.

Experimental: `VTSFM_FUSE_CONTEXTS=1` (Toto and TimesFM) lets requests whose
history widths round up to the same power of two share a call, including
requests with unequal lengths. Shorter histories get masked NaN padding on
the left up to the widest member, the same treatment a single ragged
request already receives. Padding at most doubles a member's context, so
short members pay more compute per call. Admission still charges each
request at its own width. The padded inputs stay within `max_forward_bytes`,
because startup requires room for a maximum-size request in every slot.
Like horizon fusion, this option requires FP32 with TF32 disabled.

TimesFM (experimental; native probe passed on an Insomnia L40S and RTX A6000, A100 probe
pending in [#155](https://github.com/vinli0921/vTSFM/issues/155)) shares a call only between
histories that pad to the same number of 32-point input patches. TimesFM
normalizes each history after left-padding it with masked zeros to the next
patch, so a shorter member padded to the widest member gets the same values,
mask and statistics as it would alone; wider buckets would change them. With
this option, fused TimesFM requests use the split-linear layout at any
geometry on the GPUs in `FUSED_ANY_SHAPE_CAPABILITIES` (the A100, and the L40S
and RTX A6000 after their probes passed), not
only the shapes listed in the runtime, so requests
with different trace-sized shapes can share one decode.

The fusion limit applies to the rows in a shared call. A request with
unequal lengths or more rows than the fusion limit runs alone if it passes
admission. The default policy permits up to four slots. Some eager FP32
configurations permit up to 16. See [numerical admission](numerical-admission.md)
for each adapter's limits and the [A100 checks](https://github.com/vinli0921/vTSFM/issues/12).

The worker creates a [prepared batch](execution-contract.md) only when
several requests share a call. Mask validation synchronizes with the GPU.
Each adapter manages normalization, patching and attention.
[Forecast-block scheduling](continuous-batching.md) uses a different worker
and scheduler.

### Check TimesFM batching

Run this test on an idle Linux GPU in the TimesFM environment.

```bash
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_TIMESFM_BATCHING=1 PYTHONPATH=src:tests \
  .venv-timesfm25/bin/python -m pytest tests/test_timesfm_http_batching.py -q -s
```

The test starts a local server and queues distinct HTTP requests. It checks
the completed worker trace and compares each result with a separate forecast.

## Manual transport probe

Run this test on an idle Linux GPU with the adapter environment installed.

```bash
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_TRANSPORT_ENGINE=1 PYTHONPATH=src:tests \
  .venv-timesfm25/bin/python -m pytest tests/test_transport_engine.py -q -s
```

The test starts a real vLLM engine with dummy weights. A test extension
registers a fake model. The test pauses scheduling, queues requests through
the engine and resumes scheduling. This puts the requests in one worker
step without a timer or a scheduler patch.

The model returns a fingerprint of the values and metadata, the invocation
count and the number of requests. The test checks that one forward pass
receives all requests and that later slot reuse preserves their data.
Only the test copies contexts to the CPU to calculate fingerprints.
A separate check reproduces the shared-field overwrite.

Run the metadata tests on the CPU without Torch or vLLM.

```bash
.venv/bin/python -m pytest tests/test_transport.py -q
```

## Manual routing probe

Run the routing tests on the same idle GPU.

```bash
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_ROUTING_ENGINE=1 PYTHONPATH=src:tests \
  .venv-timesfm25/bin/python -m pytest tests/test_routing_engine.py -q -s
```

The fake runtime uses the production worker, model, pooler and IO processor.
The tests reverse the payload order and reuse slots. They compare isolated
and concurrent results for requests with one, two or three series and
different horizons and quantiles. The HTTP cases check 13 distinct responses.
Malformed shapes test error recovery and single use of the routing metadata.

To check routing with a real Toto model, run this command in its environment.

```bash
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_ROUTING_ENGINE=1 VTSFM_ROUTING_REAL_ADAPTER=toto2 \
  PYTHONPATH=src:tests .venv-toto2/bin/python -m pytest tests/test_routing_engine.py -k real_model -q -s
```

This test compares 12 requests under isolated and concurrent serving.
Use [model integration tests](model-integration.md) for an independent
native reference. The manual probes run separately from the Modal suite.
They do not measure forecast accuracy or performance.

Run the CPU routing tests without Torch or vLLM.

```bash
.venv/bin/python -m pytest tests/test_transport.py tests/test_routing.py -q
```
