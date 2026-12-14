# TimesFM complete-forecast CUDA graph experiment

The [TimesFM HTTP serving experiment](timesfm-graph-serving.md) builds on this
fixed-owner implementation.

See the [measured four-arm results](baselines/2026-11-13-full-forecast-graphs/README.md)
for source pins, setup/memory costs, validation and measurement limits. Those
measurements used separate sign prefills. Rerun all four arms to measure the
current batched prefill.

`FixedForecast` in `adapters/timesfm25/full_graph.py` captures the complete
numerical forecast in one CUDA graph: outer normalization, one prefill for both signs,
all continuation blocks and running statistics, both heads, quantile correction,
denormalization and positivity handling. It uses the optimized stepper and shared
neural helper; no decoder is replaced by a cached prediction.

This page describes the in-process experiment. The owner accepts
one fixed batch/context/horizon of finite, equal-length, contiguous CUDA FP32 histories.
Calls are serialized; concurrent use of one owner is unsupported. Dynamic shape
caches, ragged masks, per-block joins, admission and request cancellation are not
implemented. Construct another owner when geometry changes.

## Capture and ownership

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

Use independent eager FP32 serving for workloads that require native parity.
Select split flips to run the normal and sign-flipped histories in the native
batch geometry.

```bash
VTSFM_TIMESFM_FLIP_LAYOUT=split ./scripts/serve.sh --adapter timesfm25 \
  --forecast-execution eager --forecast-precision fp32
```

On the A100 at `e3cef7c8`, this mode matched the independent native GPU
reference bit for bit across six HTTP integration cases and five AssetOpsBench
signals (25,290 values). The five-signal check includes all 4,320 values for
Chiller 6 condenser water flow. It used `atol=rtol=1e-4`.

At B5/C512/H96 on condenser water flow, the default packed eager decoder missed
69 of 4,320 values at that tolerance. The result was the same with either
quantile assembly implementation.

The first decoder mismatch was in the tokenizer's hidden linear projection,
with bit-identical inputs for each half. Packing changed the flattened GEMM
from 80 to 160 rows on the pinned A100 stack. The split call selected
`ampere_sgemm_64x32_sliced1x4_tn` and the packed call selected
`ampere_sgemm_32x128_tn`. The first projection already differed by up to
`4.77e-7`. Same-input comparisons found differences in 86 of 89 linear calls
throughout the decoder.

The experimental `split-linear` layout keeps one packed decoder call and a
packed attention batch. Each linear runs separately for the positive and
negative inputs so the GEMM keeps the native shape. The fast path requires
independent eager FP32 serving, a CUDA SM80 device and a fully observed
B5/C512/H96 input. Other devices, shapes and masked inputs take the full
split path.

```bash
VTSFM_TIMESFM_FLIP_LAYOUT=split-linear ./scripts/serve.sh --adapter timesfm25 \
  --forecast-execution eager --forecast-precision fp32
```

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
AssetOpsBench signals. The integration cases exercise the split fallback.
The five-signal run includes condenser flow on the SM80 fast path. The
parity gate remained `atol=rtol=1e-4`.

Whole-forecast cross-request fusion, block scheduling, and this fixed graph
use their own batch geometries. Qualify them against native separately for
workloads with parity requirements.
See the [eager and compile comparison](baselines/2026-11-25-timesfm-compile/README.md)
and [parity investigation](https://github.com/vinli0921/vTSFM/issues/123).

## Manual validation

Use the pinned Linux TimesFM environment, cached checkpoint and an idle GPU.

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=4 TRITON_F32_DEFAULT=ieee
export TRITON_CACHE_DIR="$PWD/results/full-graph-triton-ieee"
export VTSFM_RUN_TIMESFM_FULL_GRAPH=1 VTSFM_RUN_TIMESFM_NATIVE_KV=1
export PYTHONPATH=src:tests:.
.venv-timesfm25/bin/python -m pytest tests/test_timesfm_full_graph.py -q \
  --basetemp results/full-graph-validation-NEW
```

The checks cover A→B→A changed inputs, retained output ownership, independent
rows, batches of 1/2/8, C31/32/33/512/8192 and H1/128/129/257/1024. All nine
quantiles use `rtol=atol=1e-4`. They also reject changes to input shape, device,
dtype, contiguity and finiteness, and check paged resource release after close
or a capture failure. Full-model tests run manually on an idle GPU.

## Matched performance comparison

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
