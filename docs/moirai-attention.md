# Moirai FP32 attention on the HPML A100

This study follows [#130](https://github.com/vinli0921/vTSFM/issues/130).
Moirai uses the optimized univariate path for eager FP32 whole forecasts.
Set `VTSFM_MOIRAI_ATTENTION=upstream` for the original uni2ts implementation.
[Other execution modes](compiled-execution.md#moirai-attention-and-precision)
keep their previous defaults.

## Why the old path failed

The [earlier optimization](baselines/2026-12-03-moirai-w1/README.md)
removed the constant per-head bias and changed the SDPA layout from five
dimensions to four. Both changes affect FP32 rounding. In the first layer,
the projected queries, keys and values were identical. The first difference
appeared at the attention output. On Chiller 6 condenser flow the largest
absolute native value that failed the comparison was 8.54, in a history
that reaches over 10,000.

| A100 control on B5/C512/H96 | Max first-layer attention difference | Forecast misses out of 4,320 |
| --- | ---: | ---: |
| Original 4-D fused SDPA without bias | 6.56e-6 | 74 |
| Native 5-D SDPA without bias | 5.07e-7 | 81 |
| 4-D SDPA with bias | 7.63e-6 | 76 |
| 4-D math backend with bias | 0 | 0 |
| 5-D SDPA with compact bias | 0 | 0 |

The revised code keeps the 5-D math backend and reads each head's learned
equal-variate weight directly. It broadcasts a single masked bias when all
rows share a mask. Rows with different padding keep separate masks.
The six layers and both projections reuse rotary lookup results for the
same positions within one encoder call. A new recursive pass gets fresh
lookups. This path uses no sensor-specific rule or second forecast.

## Native CUDA checks

All comparisons used `atol=rtol=1e-4` against independent native inference.
The integration profile includes ragged and recursive examples. The
[accuracy profiles](model-integration.md) used all nine quantiles at C512/H96.
The two sets of windows can overlap.

| Default HTTP profile | Cases | Values | Outside tolerance | Max absolute error |
| --- | ---: | ---: | ---: | ---: |
| Integration | 6 | 2,826 | 0 | 9.54e-7 |
| Five signals, five origins each | 5 | 21,600 | 0 | 0 |
| Five signals, 87 non-overlapping forecast windows | 13 | 75,168 | 0 | 0 |

On the same A100, all 125 Moirai attention, runtime, precision and stepping
tests passed. Four additional admission tests passed. Two checked rejection
before model execution. Two used HTTP with univariate attention to check
maximum-size requests, routing and cancellation.

## HTTP serving

HPML used an A100-SXM4-40GB, driver 595.91.07, Torch 2.14.0+cu130,
vLLM 0.33.0 and the pinned Moirai checkpoint `30f43ff0`.
HPML tested the implementation and tests in this branch on top of
`598c346f`. The temporary validation commit was `e022b68c`.
All servers used eager FP32, TF32 disabled, and JSON.
The two vTSFM arms used four slots and an eight-row limit.
W1 and W2 used one client. W3 used seeded Poisson
arrivals. Each row uses C2048/H96 with Chiller 6 supply temperature.

The benchmark rotated FastAPI, `vtsfm-whole` (explicit upstream attention)
and `vtsfm-moirai-univariate` (the new whole-forecast default) over three
rounds. Each server warmed up on the workload cases before timing 100
requests per point. Throughput pools completed requests over total wall
time. Latency percentiles pool the individual requests across all rounds.
W3 includes queueing from the scheduled arrival time.

| Workload | FastAPI req/s | Upstream req/s | Revised req/s | Old fused req/s¹ | Upstream → revised p95 (ms) | Upstream → revised p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 B1 | 23.50 | 23.05 | 25.51 | 25.49 | 44.91 → 41.90 | 49.09 → 45.06 |
| W2 B8 | 12.69 | 14.60 | 16.21 | 16.23 | 73.25 → 65.88 | 81.31 → 73.93 |
| W3 at 80/s | 23.24 | 75.23 | 77.97 | 77.87 | 154.53 → 116.30 | 178.63 → 132.54 |
| W3 at 160/s | 23.48 | 84.11 | 102.91 | 94.55 | 589.28 → 352.89 | 652.58 → 376.29 |

¹ The old fused comparison used the same workload and GPU in a separate
three-round run on `598c346f`. Small differences from this run can reflect
run order. Its supply-temperature responses passed even though condenser
flow failed.

The revised path led both controls in every W1 round. Pooled W1 throughput
improved 8.5% over FastAPI and 10.7% over upstream
vTSFM. The old fused path served 25.49 req/s.

| Revised path | Round 1 req/s | Round 2 req/s | Round 3 req/s | Pooled p50 (ms) | Peak NVML (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 | 25.53 | 26.23 | 24.81 | 38.86 | 1434.56 |
| W2 | 15.99 | 16.52 | 16.12 | 60.96 | 1434.56 |
| W3 at 80/s | 78.26 | 79.88 | 75.87 | 78.97 | 1440.56 |
| W3 at 160/s | 102.84 | 103.39 | 102.52 | 229.07 | 1440.56 |

All 3,600 timed HTTP responses passed the native check. The revised path
accounted for 1,200 responses and 2,851,200 values. W1 and W2 matched
exactly. W3 had a maximum absolute error of 3.81e-4, within the combined
absolute and relative tolerance. Its p99 stayed below 500 ms in every round.

W3 throughput includes the time to drain the queue. A 100-request burst at 160/s measures
overload handling. It does not establish sustained capacity at 160/s.

## Direct stress test

The offline B64/C7168/H96 case exceeds the eight-series HTTP cap. It used
`benchmarks.moirai_attention.series(64, 7168, 7)` with the pinned forecast
wrapper. Three rounds rotated the arms. Each arm ran two warmups and ten
synchronized forecasts per round. The table shows the median of the round
medians and the highest peak allocated by Torch after warmup. All 55,296
values passed before and after timing in each round.

| Implementation | Median time | Peak allocated | Max absolute error |
| --- | ---: | ---: | ---: |
| Upstream | 971.1 ms | 11.53 GiB | 0 |
| Old 4-D fused | 567.0 ms | 4.76 GiB | 3.81e-5 |
| Revised 5-D | 763.4 ms | 8.94 GiB | 0 |

The revised version reached 1.27× the upstream speed and used 22.5% less
peak memory. Its 5-D math backend still materializes scores, so the
old fused kernel retains a larger advantage on this synthetic workload.

## Reproduction

Start with an idle A100 and the pinned Moirai environment. Prepare the
[AssetOpsBench files](model-integration.md) and the Moirai workload manifest
from the [cross-engine guide](../benchmarks/engines/README.md).

```bash
export PYTHONPATH=src:tests:.
unset VTSFM_MOIRAI_ATTENTION
./scripts/test-models.sh --adapter moirai2 --profile integration --gpu 0
for windows in 5 non-overlapping; do
  .venv/bin/python -m benchmarks.model_evaluation prepare --data-dir data \
    --assetops-signals --signal-windows "$windows" --output "data/moirai-$windows.json"
  ./scripts/test-models.sh --adapter moirai2 --profile accuracy --gpu 0 \
    --cases "data/moirai-$windows.json"
done
.venv-moirai2/bin/python -m benchmarks.engines.run --adapter moirai2 \
  --cases results/moirai-w1-cases.json --output results/moirai-130 \
  --engines fastapi vtsfm-whole vtsfm-moirai-univariate --payload-form json \
  --workloads w1 w2 w3 --rates 80 160 --rounds 3 --requests 100
```

The admission tests supply `--forecast-limits`, which selects upstream
attention by default. To repeat the four tests with the same attention
setting as the HPML run, set the override for this command only.

```bash
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 VTSFM_TEST_PRECISION=fp32 \
  VTSFM_RUN_ADMISSION_ADAPTER=moirai2 VTSFM_MOIRAI_ATTENTION=univariate \
  PYTHONPATH=src:tests:. .venv-moirai2/bin/python -m pytest -q tests/test_model_admission.py
```

## Whole-forecast replay

Use `./scripts/serve.sh --adapter moirai2 --moirai-forecast-graph` for repeated
requests with five complete histories of 512 points and a horizon of 96.
The worker captures the first 64 steps, the remaining 32 steps and the final
quantile reduction in one CUDA Graph. It copies new histories into the graph
and returns an independent result for each request. The scheduler sees one
whole forecast. This differs from replaying a recursive block between
scheduler calls.

The worker validates the fixed sample, time and variate IDs before capture.
The second round repeats those IDs for nine trajectories per row. The
graph keeps its masks and rotary tables alive even when other requests
replace cached forecast wrappers. For different shapes or padded histories,
the worker uses eager execution and the same history-length groups as native
inference. On Chiller 6, shortening one history to 511 points exposed an
FP32 rounding error in another row when all five ran together.

### Mixed bursts

Use the mixed mode when long requests have complete 512-point histories
and a horizon of 1,024. It enables four scheduling slots and a limit of
eight rows per model call.

```bash
./scripts/serve.sh --adapter moirai2 --moirai-forecast-graph mixed
```

The worker captures four graphs at startup, one each for 2, 4, 6 and 8
rows. Each graph runs all 16 decoder rounds and their quantile reductions.
The worker keeps the original row count of each 1,024-step request.
Combining clients in one matrix multiplication can change rounding across
16 rounds. Shorter forecasts can still share calls. The worker uses eager
execution for other shapes and for padded histories.

Mixed mode uses optimized univariate attention by default. Set
`VTSFM_MOIRAI_ATTENTION=upstream` for a comparison with block replay.

### Fused requests

Use fused mode for 2,048-point histories and a 96-step horizon.

```bash
./scripts/serve.sh --adapter moirai2 --moirai-forecast-graph fused
```

The worker uses four scheduling slots and permits eight rows per model
call. It captures a graph for each batch size from one to four rows.
Partial batches replay without waiting for four rows. Larger batches,
left-padded histories and other shapes run eagerly. Fused replay requires
optimized univariate attention.

### Dynamic mode (experimental)

```bash
./scripts/serve.sh --adapter moirai2 --moirai-forecast-graph dynamic \
  --max-num-seqs 4 --forecast-batch-rows 8
```

Dynamic mode captures graphs while serving and keeps the ordinary slot
count and row limit. A call shape runs eagerly
twice. Its third call captures the graph inside that request, which adds
the capture time to that one request. While calls arrive back to back (less
than 20 ms since the last call ended), the capture waits for an idle moment
or the shape's ninth call. When the cache is full, a new shape evicts the
least recently used graph only on its ninth call. The worker keeps the 32 most recently used
graphs (`VTSFM_MOIRAI_FORECAST_GRAPH_LIMIT`, 1 to 64). When less than 2 GiB of
device memory is free, a shape due for capture keeps the resident graphs, runs
eagerly and is tried again after the usual eager calls. A capture that runs
out of memory keeps its shape eager for the life of the server.
Each live graph captures and replays on a CUDA stream of its own, created
outside PyTorch's pool of 32 stream handles and reused after eviction, so at
most the limit plus one streams exist. Destroying a graph clears the cuBLAS
workspaces PyTorch caches for its capture stream, so graphs that shared a
stream could lose the workspace they still used, as the TimesFM dynamic cache did.

To avoid capturing inside the first requests, an operator can list shapes to
capture before the worker is ready: `VTSFM_MOIRAI_FORECAST_GRAPH_WARM`, for
example `1x512x96,2x1024x128`. Each entry is a cache key in the form the
snapshot's `replays_by_shape` uses (rows, context width and horizon, both
multiples of 16), so the most replayed shapes of one run can seed the next
launch. The list needs the dynamic mode, may not repeat a shape or exceed the
graph limit, and every shape must pass the numerical admission limits; an
invalid list fails at launch. Startup captures use the request capture path
with three warmups, since no eager call has settled their allocations. With less
than 2 GiB free, a shape is skipped and may be captured later in serving; a
capture that runs out of memory marks that shape failed (it then runs
eagerly). Either way the rest are still captured; any other error fails the launch. The snapshot counts them
as `startup_captures`, and the startup time is in `setup.seconds`. Afterwards
they are ordinary cache entries. List the most used shapes first: the last
listed shape is evicted first, and an evicted one needs the usual eager calls before it is captured
again.

Calls in the same patch counts share a graph: a shape is the rows, the
context in 16-point patches and the horizon in 16-point patches. Every
replay replaces all six native input tensors of the graph with the call's
own, so a partial first patch is masked as it would be eagerly and a later
call on the 16-point grid does not inherit those masks. The response keeps
its own horizon. Longer left padding, different patch counts and whole decode
rounds are not shared, because they change the forecast. Calls with padded
rows run eagerly. Resident graphs hold GPU memory outside the
numerical admission envelope, and this mode has no measured memory ceiling.

### Requirements for all graph modes

Use synchronous FP32 execution on one GPU with fixed weights and TF32
disabled. Leave block scheduling and compilation off. Measure startup and
peak GPU memory separately from warm throughput. Mixed and fused modes
each keep four graphs in memory, even during eager fallback.

### Reproduce the fixed-mode HTTP comparison

Prepare the [pinned AssetOps signals](model-integration.md#assetops-signals)
and cache the Moirai checkpoint. Use an idle GPU. Choose a new output
directory for each run.

```bash
.venv/bin/python -m benchmarks.model_evaluation prepare --data-dir data \
  --assetops-signals --signal-windows 5 --output data/accuracy-five-signals.json
PYTHONPATH=src:tests:. .venv-moirai2/bin/python -m benchmarks.moirai_graph_http \
  --cases data/accuracy-five-signals.json --gpu 0 --port 18579 \
  --output results/moirai-forecast-graph
```

The benchmark uses the Chiller 6 condenser water flow request. Each of three
pairs starts fresh servers in alternating order. Both use one HTTP client,
one slot and optimized FP32 attention. Each trial excludes five warmups and
times 100 requests from pre-encoded JSON through response decoding.
The driver compares seven untimed responses per server with native forecasts
at `atol=rtol=1e-4`. These checks cover changed values, reversed rows, a
33-step forecast, one shorter history and repeats of the original input.
It verifies one capture per replay server and a replay for every warmup and
timed request. The manifest reports the ratio of the two median rates.

### HPML A100 results

On the A100-SXM4-40GB, whole-forecast replay reached **2.56×** the median
throughput of the optimized eager path on this fixed input.

| Mode | Trial rates (requests/s) | Median requests/s | p50 (ms) | p95 (ms) | Peak GPU residency (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | 24.77, 23.36, 23.33 | 23.36 | 41.80 | 44.74 | 1,158.56 |
| Whole graph | 59.86, 60.43, 56.91 | 59.86 | 16.36 | 18.15 | 1,254.56 |

Each column summarizes the median of three trials. Graph setup took a
median of 0.47 s and peak sampled GPU residency increased by 96 MiB.
Each graph server recorded 105 replays during warmup and timing with no
fallback or recapture. Each server matched all 27,405 values across seven
untimed native comparisons, including the two eager fallback cases.
The timing applies to repeated, equal-length requests with a fixed horizon.
Mixed traffic and block scheduling require separate measurements.
