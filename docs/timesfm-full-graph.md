# TimesFM complete-forecast CUDA graph experiment

The [TimesFM HTTP serving experiment](timesfm-graph-serving.md) builds on this
fixed-owner implementation.

See the [measured four-arm results](baselines/2026-11-13-full-forecast-graphs/README.md)
for source pins, setup/memory costs, validation and measurement limits. Those
measurements used separate sign prefills. See the
[split-linear measurements](#split-linear-measurements-on-hpml) for the current paths.

`FixedForecast` in `adapters/timesfm25/full_graph.py` captures the complete
numerical forecast in one CUDA graph. It includes outer normalization, one
prefill for both signs, all continuation blocks and running statistics, both
heads, quantile correction, denormalization and positivity handling.

The in-process owner accepts finite, equal-length, contiguous CUDA FP32
histories. It fixes the context length, horizon and number of series in each
request at setup. By default all rows belong to one request. For four
independent single-series requests, pass `request_rows=(1, 1, 1, 1)` to
`FixedForecast`. These two layouts need different projections even when
both input tensors have four rows. Serialize calls and create a new owner
if the shape or request boundaries change.

## Capture and ownership

Warmup and capture use the same request boundaries for every block. Replay
executes the captured kernels without selecting the projection sizes again.
Dense prefill uses a known-position hook to avoid upstream CUDA-scalar slice
bounds. Paged execution freezes one stream-major prefill plan and one plan
per continuation, holding independent `(series, sign)` leases until owner destruction. All warmup,
capture, replay and teardown use the arena's owning CUDA stream.

GPU initialization and counter/statistics resets are captured on every forecast.
Paged prefixes are overwritten before use; Python trace state is not replayed.
The graph is synchronized and destroyed before its plans or leases are freed.
Leases deliberately remain held between forecasts, including the eager control.

Captured kernels keep the original parameter addresses and precision settings.
Replacing a model parameter or changing TF32 or matmul precision settings after
capture can silently change eager results while graph replays continue using the
captured configuration. Close and recreate the owner after either change.

Both modes use the same `run` wrapper: validate finite inputs, copy into the
static CUDA input, execute the complete eager body or replay its graph, and
clone an independently owned output. Validation, staging and cloning remain
outside the captured graph and inside the measured call. Returned outputs are
not aliases of the graph's reusable output.

## Serving with strict native parity

TimesFM defaults to `split-linear`. Independent eager forecasts support
FP32, TF32 and BF16. Attention can process both signs in
one decode. Each linear layer processes each request and sign at its native
batch size. For example, when one request has one series and another has
two, the projection sizes are `1, 2, 1, 2`. If any request has fewer than
four series, hidden-state RMS normalization uses the same boundaries on
four-patch blocks. This includes 128-point prefill and continuation.

Compute the history mean and standard deviation per request before joining
the rows. A reduction over 13 rows can round differently from separate
reductions over five and eight rows on an A100. This difference can affect
forecasts even when all projection sizes match native execution.

For ordinary whole forecasts, the runtime checks **each request** before
it combines the signs. Each request must have fully observed CUDA FP32
inputs on SM80 and match a row in this table. History lengths and forecast
steps must also match across requests in a shared call.

| Series per request | History points | Forecast steps |
| --- | --- | --- |
| 1–16 | 128, 512, 1024, 2048, 7168, 8192 | 96 |
| 1 or 2 | 128 or 512 | 128, 129, 256, 384, 513, 1024 |
| 1 | 128 | 17 |
| 2 or 7 | 128 | 32 |
| 1 | 2048 | 1024 |
| 16 | 2048 | 800 |
| 16 | 8192 | 1024 |

If any request fails this check, the runtime runs two decodes per request
for the whole group. This includes masked inputs, other shapes and other
GPU architectures. A [fixed graph](timesfm-graph-serving.md) that declines
a call passes it back to this ordinary whole-forecast path.

[Block scheduling](continuous-batching.md), positioned forecasts and
matching fixed graphs use the stepper directly. They preserve request
boundaries on each block without applying the table above. Their execution
and parity checks are separate from the whole-forecast measurements.

```bash
./scripts/serve.sh --adapter timesfm25
```

Leave `VTSFM_TIMESFM_FLIP_LAYOUT` unset or set it to `split-linear`.
Use `split` only as a two-decode control for independent FP32 whole
forecasts. Fusion, block scheduling, positioned forecasts, fixed graphs,
TF32 and fused patch statistics require `split-linear`. The launcher
rejects the retired `packed` value.

The fixed TorchScript export for the cross-engine benchmark captures two
signs for one 2,048-point series at horizon 96. Rebuild older artifacts.
The loader checks the declared projection layout before accepting a trace.
See [compiled execution](compiled-execution.md) for the Inductor scopes.

## Split-linear measurements on HPML

On December 14, 2026, the HPML A100-SXM4-40GB ran TimesFM 3.0.2 with
Torch 2.14.0+cu130. The table compares revision `128676d4` with the
request-aware split-linear implementation. Inputs stayed on the device.
Each cell reports the median of 200 synchronized warm calls across two
rounds. The second round reversed the order. The timed inputs passed the
independent native FP32 check before and after timing at `atol=rtol=1e-4`.

| Direct call | Requests × series | History | Horizon | Prior median | Split-linear median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense graph, Chiller flow | 1 × 5 | 512 | 96 | 19.27 ms | 14.46 ms |
| Dense graph, fused | 4 × 1 | 2048 | 96 | 26.85 ms | 36.51 ms |
| Dense graph, long forecast | 1 × 2 | 512 | 1024 | 55.64 ms | 76.87 ms |
| Paged graph, long forecast | 1 × 2 | 512 | 1024 | 52.20 ms | 73.62 ms |
| Fused patch statistics | 4 × 1 | 2048 | 96 | 45.32 ms | 65.49 ms |

The earlier five-series graph used two independent sign passes. It now
shares attention across signs. The other rows previously used larger
combined projections. Preserving each request's native projection sizes
increased latency on those rows. These direct times exclude HTTP, queueing,
graph setup and compilation.

The earlier implementation also failed the separate Chiller flow test
on block scheduling, patch fallback and long-graph fallback. Each missed
69 of 4,320 values. Fusion of a five-series and an eight-series request
missed 192 of 11,232 values. The split-linear rerun had zero misses in
these cases. The table excludes timing comparisons on failed inputs.

## Historical independent-forecast results

Revision `128676d4` records the following A100 measurements, including
the former packed control. Use that revision to reproduce the three-layout
comparisons. These timings predate the change to per-request projections
in fused calls, scheduled blocks and fixed graphs.

### Shape coverage on the HPML A100

The FP32 sweep compared all nine quantiles with the pinned native CUDA
forecast at `atol=rtol=1e-4`. It covered 194 inputs across all 126 shapes,
including 20 single-series shapes. Inputs included Chiller 6, MetroPT,
synthetic histories and tiled sensor windows for long contexts. These are
parity checks. Repeated and tiled windows do not measure forecast accuracy.

| Layout | Values compared | Outside tolerance |
| --- | ---: | ---: |
| Two decodes | 1,565,856 | 0 |
| One decode with packed projections | 1,565,856 | 44,646 |
| One decode with `split-linear` | 1,565,856 | 0 |

Both split layouts matched native exactly. With only linear projections
split, the same sweep missed 31 values at B1/C2048/H1024 and five at
B3/C128/H96. A layer trace showed that hidden-state RMS normalization
could change rounding on four-patch blocks. Splitting that operation for
the affected sizes removed the differences without splitting attention.

With TF32 enabled on both sides, the same 194 inputs matched native
TF32 exactly with `split-linear`. Packed projections missed 423,536 of
1,565,856 values at the same tolerance across 156 inputs.

With [BF16](precision.md#timesfm-independent-forecasts), all 1,565,856 values
across the same 194 inputs matched the native forecast exactly. Both paths used
the same BF16 weight and activation conversions. This comparison checks the
serving implementation at that precision.

Run the TF32 checkpoint sweep in a fresh process on an idle A100.
For BF16, set `VTSFM_TEST_PRECISION=bf16` and `NVIDIA_TF32_OVERRIDE=0`.

```bash
VTSFM_TEST_ADAPTER=timesfm25 VTSFM_TEST_PRECISION=tf32 NVIDIA_TF32_OVERRIDE=1 \
  .venv-timesfm25/bin/python -m pytest -q tests/test_forecast_runtime.py \
  -k test_timesfm_default_batches_attention_with_native_projections
```

The checkpoint test in `tests/test_forecast_runtime.py` checks all enabled
shapes on a separate synthetic input. It verifies one decode, two
native-sized tokenizer projections per block and agreement with the
independent native forecast.

### Single-series latency on the HPML A100

| Chiller 6, H96 | Full split p50 | Split-linear p50 | Packed p50 | Speedup over full split |
| --- | ---: | ---: | ---: | ---: |
| Supply temperature, C2048 | 162.45 ms | 88.83 ms | 86.06 ms | 1.83× |
| Condenser water flow, C512 | 103.00 ms | 58.21 ms | 52.37 ms | 1.77× |

Each layout ran three rounds in rotating order. Each round covered five
warmups and 100 timed forecasts. Timings include input staging, the
forecast, the host copy and CUDA synchronization. They exclude HTTP and
parity checks. The supply temperature window advanced 32 points per call.
The flow window advanced 13 points. Long sequences reused the source data.
Both split layouts matched all 90,720 values per signal. Packed decoding
missed 863 flow values in 39 of 105 windows.

At B16/C8192/H1024, peak additional Torch allocation was 2.79 GiB for
both single-decode layouts and 1.55 GiB for two decodes. These measurements
exclude the resident models and inputs.

### Default-path checks on December 14, 2026

On the HPML A100-SXM4-40GB, the change based on `598c346f` matched the
independent native CUDA reference exactly over vLLM HTTP. With no flip
override, the launcher selected `split-linear` in eager FP32 with TF32 off.
The gate stayed at `atol=rtol=1e-4`.

| Profile | HTTP cases | Values compared | Maximum absolute error |
| --- | ---: | ---: | ---: |
| Integration | 6 | 3,690 | 0 |
| Five windows per signal | 5 | 21,600 | 0 |
| Non-overlapping windows | 13 | 75,168 | 0 |

### Single-client HTTP throughput on the HPML A100

Each column gives median requests per second over three trials. Each
trial used a fresh server, five warmups per shape and 100 timed requests
per shape. The layout order rotated. Startup, first requests and native
parity checks before and after timing were outside the timed interval.
The speedup compares split-linear with full split using unrounded rates.

| Shape | Full split | Split-linear | Packed | Speedup |
| --- | ---: | ---: | ---: | ---: |
| B1/C128/H96 | 9.83 | 14.65 | 18.42 | 1.49× |
| B1/C512/H96 | 8.52 | 14.38 | 15.93 | 1.69× |
| B1/C2048/H96 | 5.59 | 9.74 | 10.49 | 1.74× |
| B4/C512/H96 | 8.30 | 13.94 | 15.27 | 1.68× |
| B16/C2048/H96 | 4.88 | 6.53 | 6.77 | 1.34× |
| B2/C512/H1024 | 1.33 | 2.02 | 2.59 | 1.52× |

The H96 cases used the first eligible MetroPT window for each shape.
The H1024 case used the W4 replay input because complete future labels
were unavailable. All three layouts passed parity on the timed inputs.
These rates apply to independent eager FP32 requests. Cross-request
fusion and block scheduling have separate benchmarks.

### Earlier B5 and B8 measurements

Before the shape expansion, the packed control missed 69 of 4,320
condenser-flow values at B5.
At B8, it missed 103, 92 and 18 values in three requests, or 213 of
20,736. Both split layouts matched every value.

| Chiller 6 condenser flow | Packed p50 | Default p50 | Full split p50 |
| --- | ---: | ---: | ---: |
| B5/C512/H96 | 54.07 ms | 59.16 ms | 105.22 ms |
| B8/C512/H96, first request | 53.75 ms | 58.99 ms | 105.91 ms |

These medians cover synchronized `runtime.forecast` calls with inputs
already on the GPU. Each layout ran three rounds of 100 calls. The order
rotated each round. Timing excluded five warmups per layout per round,
parity checks and HTTP. The host used driver 595.91.07, Torch 2.14.0+cu130
and vLLM 0.33.0.

### Why packed projections can miss tolerance

On the A100 at `e3cef7c8`, full split matched the independent native GPU
reference bit for bit across six HTTP integration cases and five AssetOpsBench
signals (25,290 values). The five-signal check includes all 4,320 values for
Chiller 6 condenser water flow. It used `atol=rtol=1e-4`.

At B5/C512/H96 on condenser water flow, the packed eager decoder missed
69 of 4,320 values at that tolerance. The result was the same with either
quantile assembly implementation.

The first decoder mismatch was in the tokenizer's hidden linear projection,
with bit-identical inputs for each half. Packing changed the flattened GEMM
from 80 to 160 rows on the pinned A100 stack. The split call selected
`ampere_sgemm_64x32_sliced1x4_tn` and the packed call selected
`ampere_sgemm_32x128_tn`. The first projection already differed by up to
`4.77e-7`. Same-input comparisons found differences in 86 of 89 linear calls
throughout the decoder.

The A100 condenser-flow comparison used the same loaded model and 30
synchronized direct runtime calls per arm, in three rotations of ten per
arm. Warmup and parity checks ran outside timing. Both split layouts
matched the independent native forecast bit for bit at `atol=rtol=1e-4`.

| Flip layout | Direct p50 | Native tolerance misses |
| --- | ---: | ---: |
| Packed | 53.12 ms | 69 / 4,320 |
| Split | 104.35 ms | 0 / 4,320 |
| Split linear | 58.25 ms | 0 / 4,320 |

Split linear reduced this direct median by 44% relative to full split.
Serving revision `2fbaa2d3` matched independent native bit for bit over HTTP
for all 25,290 values across the six integration cases and all five archived
AssetOpsBench signals. Those integration cases exercised the split fallback.
The five-signal run included condenser flow on the SM80 fast path. The
parity gate remained `atol=rtol=1e-4`.

See the [eager and compile comparison](baselines/2026-11-25-timesfm-compile/README.md)
and [parity investigation](https://github.com/vinli0921/vTSFM/issues/123).

## Manual validation

Use the pinned Linux TimesFM environment, cached checkpoint and an idle GPU.
For independent forecasts, follow the [model integration guide](model-integration.md)
with `--adapter timesfm25`. Prepare the two AssetOpsBench manifests with
`--signal-windows 5` and `--signal-windows non-overlapping`.

For the fixed graph checks, run the following commands.

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=4 TRITON_F32_DEFAULT=ieee
export TRITON_CACHE_DIR="$PWD/results/full-graph-triton-ieee"
export VTSFM_RUN_TIMESFM_FULL_GRAPH=1 VTSFM_RUN_TIMESFM_NATIVE_KV=1
export VTSFM_TIMESFM_FLIP_LAYOUT=split-linear
export PYTHONPATH=src:tests:.
.venv-timesfm25/bin/python -m pytest tests/test_timesfm_full_graph.py -q \
  --basetemp results/full-graph-validation-NEW
```

The checks cover A→B→A changed inputs, retained output ownership and
independent rows. At C2048/H96 they compare both a single four-series
request and four singleton requests against independent two-pass forecasts.
They also cover B5/C512/H96 and long-horizon dense and paged forecasts.
All nine quantiles use `rtol=atol=1e-4`. The tests reject changes to input shape, device,
dtype, contiguity and finiteness, and check paged resource release after close
or a capture failure. Full-model tests run manually on an idle GPU.

## Matched performance comparison

For a direct comparison of `split` and `split-linear`, use the native FP32
archive from the five-window run. The harness checks the archive against
a fresh native forecast and rejects inputs that would fall back to two
decodes. It times synchronized calls with the inputs already on the GPU.

```bash
mkdir -p results
.venv-timesfm25/bin/python -m benchmarks.timesfm_flip_ablation \
  --archived-native /path/to/archived-native/native.json \
  --rounds 2 --timed-calls 100 --warmups 5 --output results/timesfm-flip-NEW.json
```

Use the fixed-owner harness to compare graph replay with eager execution.

```bash
.venv/bin/python -m benchmarks.timesfm_full_graph --help
.venv-timesfm25/bin/python -m benchmarks.timesfm_full_graph \
  --backend all --contexts 512 --horizons 1024 --rows 2 \
  --requests 100 --warmups 5 --setup-warmups 3 --repetitions 4 \
  --data-dir data --output results/full-graph-comparison-NEW
```

Four arms (`dense-eager`, `paged-eager`, `dense-graph`, `paged-graph`) rotate
through all order positions, using fresh processes. They share the graph-safe
prefill and fixed owner/metadata contract. The controls differ from the earlier
lifecycle-inclusive [native KV study](timesfm-native-kv.md); use the new controls
to attribute improvements to graph execution.

The harness checks A/B/A against independent native forecasts before timing.
It verifies real `CUDAGraph` instances and replay counts, records raw samples and
source/data/environment hashes, and checks GPU ownership before/after calls
outside timing. Failed/contended points retain partial samples but no successful
summary. Owned processes are cleaned up on failures/cancellation.

Setup/warmup/capture time and Torch setup peaks are reported separately. Setup
NVML peaks are not measured. Steady-state Torch and sampled NVML peaks include
held graph/private pools, metadata and paged storage. Input preparation, native
reference checks and destruction are excluded. Results are serialized in-process
forecasts, not HTTP or saturated serving throughput.

For a separate activity trace, use a new output directory with `--requests 2
--warmups 1 --setup-warmups 1 --repetitions 1 --profile`. Traces run after timing
and must show actual CUDA graph launches in graph arms. Two samples are a smoke
check, not performance evidence; graph replay need not reduce kernel counts.
