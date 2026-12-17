# Forecast-block continuous batching

The optional block path lets requests join and finish between model forecast
blocks. Each `POST /pooling` request receives its complete forecast independently;
the numerical response schema is unchanged. Normal serving still uses whole
forecasts. Partial forecast streaming is not implemented or required.

The examples and state description below cover TimesFM. The experimental
[Moirai](#experimental-moirai-quantile-rounds) and [Toto](#experimental-toto-decode-blocks)
adapters use the same scheduling bridge with their own forecast blocks.
TimesFM block execution requires `split-linear`. Leave
`VTSFM_TIMESFM_FLIP_LAYOUT` unset or set it to `split-linear`.

```bash
./scripts/setup.sh --adapter timesfm25
./scripts/serve.sh --adapter timesfm25 --continuous-batching --port 8001
```

Defaults: four scheduled slots, up to 16 fused rows, and 16 waiting/running
requests per API process. The launcher supports two to four slots; one client
can use a four-slot server. Optional settings are explicit:

```bash
./scripts/serve.sh --adapter timesfm25 --continuous-batching \
  --max-num-seqs 3 --forecast-batch-rows 8 --forecast-queue-limit 16 \
  --forecast-limits limits.json --dry-run
```

Remove `--dry-run` to serve. Numerical policies retain the tighter-only semantics
in [numerical admission](numerical-admission.md). The queue cap reuses vLLM's
API admission and **HTTP 503** response before EngineCore submission. It counts
waiting plus running requests per API process; the normal CLI uses one process.

## State and batching

TimesFM produces the first 128 forecast points during prefill, then feeds back
four 32-point patches per later 128-point block. The adapter resumes this original
algorithm; it does not approximate it with repeated shorter-horizon forecasts.
Each request owns its normalization, masks, positivity flag, independent normal
and flipped streams, running statistics, median feedback, quantile spread,
output buffer and KV caches. Feedback stays separate between flip streams.
After each block, the stepper writes the difference between the two median
forecasts into the request's output buffer. When the request finishes, it
combines that history with the two prefill spreads to assemble all nine
quantiles, correct crossings, reverse normalization and apply positivity once.
A request canceled between blocks releases its buffers before that final work.
The [A100 quantile assembly benchmark](baselines/2026-11-20-timesfm-quantile-assembly/README.md)
compared this operation with whole forecasting and the earlier block epilogue.

Prefill and autoregressive (AR) decode put all original rows before all
sign-flipped rows. The stepper reads the current request sizes before
each block. For example, a two-series request followed by a single-series
request gives projection sizes `2, 1, 2, 1`. If the first request finishes,
the next block uses `1, 1`. Four-patch blocks also use these boundaries for
hidden-state RMS normalization when any request has fewer than four series.
The stepper applies this policy directly, including for padded histories.
The [whole-forecast shape check](timesfm-full-graph.md#serving-with-strict-native-parity)
applies separately to ordinary whole forecasts.

Prefill calls can share a padded context width. AR calls can also combine
requests at different physical cache positions. The pinned upstream attention
writes every cache row through the first row's index, so simply combining those
requests would corrupt state. Equal-capacity groups temporarily gather
layer K/V for one native attention call with their original row masks.
Unequal capacities keep separate native attention calls. Each
request writes its four new patches at its CPU-known position, without reading
a CUDA counter back to the host. Attention keeps that owner's original cache
width. The adapter checks the source of the pinned model, transformer and
attention classes before it enables block decoding.

During eager CUDA FP32 decode, equal-capacity groups with dense cache rows use
one Triton copy kernel per layer. It writes the four new patches into the
request-owned K/V buffers and gathers the full-width K/V for native attention.
The forward stages a pointer table once and reuses a single pair of scratch
buffers across layers. With different capacities, each group still uses native
attention over its own cache. Ordinary decode also batches the layer counter
updates per owner, with a separate slice for each layer. The fixed-shape CUDA
graph experiment selects its original implementation for both controls.
The [H1024 A100 benchmark](baselines/2026-11-20-timesfm-decode-kv/README.md)
compares HTTP throughput, cache operations and peak memory for this change.

Cache allocations and existing prefixes persist when requests are reordered.
Initial shared prefill splits its cache by request and flip stream. Owners
with at most 18,022,400 bytes of K/V per flip retain contiguous per-layer
views of a packed buffer, trimmed to their forecast capacity. Write positions
and mask counts each have their own typed buffer. Larger owners use per-layer
clones to bound GPU memory at the admission ceiling. A singleton adopts its
original cache in place.
The [A100 prefill storage benchmark](baselines/2026-11-20-timesfm-prefill-kv/README.md)
measures copy submissions and peak memory, and checks when a retiring
peer's allocations become reclaimable.
Completion packs the final response and releases state.
Cancellation also releases state, including zero-compute housekeeping steps.
Cleanup is idempotent. Input/queue/response-formatting errors affect their own
requests; a device or model-worker failure can still require an engine restart.

## Pinned vLLM bridge

This path requires **vLLM 0.33.0 Model Runner V1, synchronous scheduling, eager
FP32, one GPU and FCFS admission**. Installed vLLM files are unchanged.

- Arrays remain raw FP32 multimodal inputs. A prompt marker represents one
  forecast block; horizon `H` uses `ceil(H/128)` markers. Markers contain neither
  observations nor text tokenizations.
- `ForecastBlockScheduler` subclasses the pinned scheduler and schedules one
  marker per request per iteration. vLLM retains ownership of queues, slots,
  progress, completion and cancellation.
- `ForecastBlockWorker` resolves actual cached engine IDs and CPU progress;
  slot compaction never relies on arrival order.
- The block pooler returns `None` until completion, then the existing result
  tensor. vLLM's pooling cursor returns finished requests independently.

Caches belong to the adapter, **not vLLM PagedAttention/KV**. vLLM considers this
wrapper attention-free because its runner does not execute the attention.
EngineCore disables chunking for no-KV wrappers; the pinned scheduler restores
it specifically for numerical block markers, using its private prefill lookahead
hook. Revalidate these isolated hooks before changing vLLM versions.

Invalid direct launches fail before model construction. Direct `LLM` users must
select both `vtsfm.block_worker.ForecastBlockWorker` and
`vtsfm.continuous_scheduler.ForecastBlockScheduler`, enable chunked prefill,
disable async scheduling and consistently set `VTSFM_CONTINUOUS_BATCHING=1`.
HTTP is the primary validated block interface; default offline calls retain
whole forecasts. TimesFM is the default block adapter; Moirai and Toto also
advertise block capability and require their experimental opt-in flags.

### Moirai 2 opt-in

Moirai's experimental block path uses the same scheduler and worker with its
own 64-point forecast rounds and request-local geometry. Enable it with
`VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS=1` and `--continuous-batching`. Set
`VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH=1` to replay eligible recursive rounds.
Direct launches also need the blocks opt-in. The
[Moirai A100 results](baselines/2026-11-25-moirai-forecast-blocks/README.md)
document the geometry, guards, and validation commands.

## Budgets and fairness

Both flip-pass caches now persist between iterations. All active requests
together must fit the configured execution-row/work limits: by default **16
independent input series and 2,580,992 work units**, not four independent 16-row
caches. New prefills wait for capacity. Mixed-horizon calls charge the largest cache
capacity for every row and split within the model-call budget, even though each
request's attention uses its own width.

Admission and fusion rows count prepared independent series. Combining both
flip passes gives an internal AR batch of `2*sum(series_count)`, at most
32 rows. Each projection still uses the original request size. The existing
work charge already includes both passes. The ceilings and persistent KV
accounting remain unchanged. The standalone eager decoder
at `b9fffd25` passed the native-parity and capacity checks described below,
including the 32-row internal AR capacity corner.

For the pinned 20-layer, 16-head, width-80 FP32 model:

```text
cache_capacity = ceil(context/32) + 4 * floor((horizon-1)/128)
persistent_KV_bytes = sum(rows * cache_capacity * 409600)
```

The factor includes K/V and both flip streams. The default full corner is
**1,861,222,400 bytes (1.73 GiB)** of persistent KV. Weights, prefill heads,
temporary attention gathers, initial shared-prefill splitting and allocator
reservation need additional memory.
The old 32 MiB accounting ceiling covers shared numerical/result staging only.

If the oldest waiter cannot fit, later admissions wait for that iteration while
active requests advance. Finite horizons and that reservation prevent a stream
of small newcomers from indefinitely starving an older large request. Host
request count is bounded separately by the API queue cap.

## Checks and reproduction

### Experimental prefill grouping

Set `VTSFM_PREFILL_GROUP_STEPS=1` when starting a TimesFM continuous server
to let an already running decode finish a block before admitting the oldest
waiting request. The scheduler considers a hold only when this can form a
larger group of compatible queued prefills within the slot, row and work
limits. With four configured slots it examines at most the first four
requests in the FIFO queue. A one-block forecast in the
examined prefix bypasses the hold. An idle worker starts immediately.

The default is `0`. A value of `2` allows up to two scheduler iterations.
The deadline belongs to the oldest waiter and cannot renew while it stays at
the head. The bound applies to the extra grouping hold. Normal waits for
busy slots or numerical capacity can last longer. The
[A100 prefill grouping experiment](baselines/2026-11-20-timesfm-prefill-grouping/README.md)
compares the one-step policy with PR #80 on long bursts and short requests.

### GPU checks

Run separately on an idle Linux GPU: the first command owns a native CUDA model.

```bash
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_TIMESFM_STEPPING=1 PYTHONPATH=src:tests:. \
  .venv-timesfm25/bin/python -m pytest tests/test_timesfm_stepping.py -q -s
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_TIMESFM_CONTINUOUS=1 PYTHONPATH=src:tests:. \
  .venv-timesfm25/bin/python -m pytest tests/test_timesfm_continuous.py -q -s
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_TIMESFM_PREFILL_HOLD=1 PYTHONPATH=src:tests:. \
  .venv-timesfm25/bin/python -m pytest tests/test_timesfm_prefill_hold.py -q -s
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_TIMESFM_PREFILL_OWNERSHIP=1 VTSFM_PREFILL_GROUP_STEPS=1 PYTHONPATH=src:tests:. \
  .venv-timesfm25/bin/python -m pytest tests/test_timesfm_prefill_ownership.py -q -s
CUDA_VISIBLE_DEVICES=0 VTSFM_TEST_ADAPTER=timesfm25 \
  VTSFM_TEST_OUTPUT=results/timesfm-block-integration-NEW PYTHONPATH=src:tests:. \
  .venv-timesfm25/bin/python -m pytest tests/test_timesfm_block_integration.py -q -s
```

The parity tolerance is `rtol=atol=1e-4`. Tests cover patch/block boundaries,
ragged histories, cohort changes, reordered rows, matching and different physical
cache positions, stable cache allocations, unchanged prefixes, independent
completion, errors and cancellation. Traces include one `cache_positions` value
per request; the older scalar `cache_position` is null for mixed-position calls.
Bounded test-only gates prove that later requests start before older ones finish
and actual AR calls batch multiple active requests. Serving has no gate files
or sleeps. The gates are not used for performance measurements.

The November checks and timing results below predate per-request
`split-linear` projections. Use the recorded revisions to reproduce them.

On 2026-11-11, standalone eager commit `b9fffd25` passed 21 pinned-checkpoint
stepper tests, three real HTTP stagger/lifecycle/capacity tests, and six
independent native CUDA versus block-mode HTTP cases. The latter include pinned
AssetOpsBench histories; maximum absolute error was `4.7684e-7` under the
unchanged `rtol=atol=1e-4` gate. These runs used the A100-SXM4-40GB, driver
595.91.07, Torch 2.14.0+cu130, vLLM 0.33.0 V1 and FP32 with TF32 disabled.
TimesFM was pinned to revision `1d952420fba87f3c6dee4f240de0f1a0fbc790e3`.

An additional test-only commit, `c2b994f6`, compared 16 ragged synthetic histories
of lengths 8,141–8,192 and horizon 1,024 against a separate official native model
with compilation disabled. The unchanged whole runtime matched bitwise. The
stepper's maximum absolute error was `9.5367e-7` for one 16-series owner and
`2.1458e-6` for four four-series owners, across all nine quantiles. Both layouts
executed seven AR calls with 32 internal rows, retained the same persistent KV
bound and released all state. This adds finite full-corner native parity coverage
under the unchanged `1e-4` gate without changing model code.

Separate finite synthetic capacity probes ran four four-series C8192/H1024
requests together, then four 16-series requests with capacity deferral. Both
exercised 16 logical series and 32 internal AR rows, matched isolated block-mode
responses, and retained the **1,861,222,400-byte** persistent KV bound.
Cancellation, response-formatting failure and completion released request state;
all owned HTTP servers stopped.

| Capacity probe | Torch peak allocated | Torch peak reserved | NVML sampled device peak |
| --- | ---: | ---: | ---: |
| Four four-series requests sharing execution | 3.67 GiB | 4.03 GiB | 5.05 GiB |
| Four 16-series requests, one active at a time | 3.14 GiB | 3.48 GiB | 4.51 GiB |

Torch peaks were reset after `empty_cache` outside each probe. NVML sampled
whole-device residency every 20 ms; it is separate from Torch allocator memory
and can miss brief peaks. These finite synthetic measurements cover the tested
shape and lifecycle behavior on this pinned stack; they are not exact total-memory
guarantees.

Tiny official-model CPU regressions need the existing TimesFM environment and
no downloaded weights:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:tests:. \
  .venv-timesfm25/bin/python -m pytest tests/test_timesfm_block_decode.py \
  tests/test_timesfm_block_state.py tests/test_timesfm_graph_prefill.py \
  tests/test_timesfm_graph_serving.py tests/test_timesfm_native_lifecycle.py -q
```

They explicitly initialize nonzero RMS scales so the mixed-position negative
control reaches meaningful attention. The original scalar-write native batch
must fail that control while independent native rows pass. These checks establish
numerical behavior and original-cache ownership, including temporary-pack cleanup.
The standalone path executes native eager math for both whole forecasts and
shared block decoding. Throughput was measured separately below.

## Offered-load comparison

```bash
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 TRITON_DEFAULT_FP_FUSION=0 \
  VTSFM_PREFILL_GROUP_STEPS=1 VTSFM_TIMESFM_FLIP_LAYOUT=split-linear \
  PYTHONPATH=src:tests:. \
  .venv-timesfm25/bin/python -m benchmarks.continuous \
  --data-dir data --output results/continuous-NEW --requests 100 \
  --warmup-requests 100 --warmup-timeout 600 \
  --modes whole,continuous --scenarios saturated --saturated-interval .001 \
  --diagnostic-requests 0
```

Single-slot whole forecasting, tuned four-slot whole batching and block mode
use identical pins, precision, queue caps and recorded arrival traces. Sparse
arrivals rotate mixed cases at one-second intervals. Saturation uses compatible
C512/H1024 requests; bursts interleave context/horizon/series-count workloads.
AssetOpsBench MetroPT histories retain documented causal fills. Queries repeat
correlated windows; no future labels or accuracy scores are fabricated.

The command selects the tuned one-step prefill grouping policy. Set
`VTSFM_PREFILL_GROUP_STEPS=0` to measure the default block scheduler. The
cross-engine comparison clears inherited `VTSFM_` overrides and uses the
default policy for its continuous arm. The TimesFM benchmark manifest
records the grouping setting and the selected flip layout.

Primary timing runs disable scheduler/worker trace writes. Separate diagnostic
servers replay a prefix to measure **engine enqueue to first scheduled block**.
That diagnostic excludes API preprocessing/IPC time before engine enqueue and
must not be interpreted as total server queue wait. Untraced end-to-end latency
includes those costs. Diagnostic timings do not replace primary latency samples.

Reports save requests/s, series/s, p50/p95, offered-arrival sojourn/dispatch lag,
queue diagnostics, rejections, failures, Torch allocator counters, 20 ms NVML
samples, exact commands, source hashes, and partial results. Use at least 100
requests per point, then paired repeats/reversed mode orders before interpreting
small differences. Repeated runner iterations and unequal-capacity attention
calls add overhead. Evaluate the measured tradeoffs against tuned whole batching;
block scheduling alone establishes no speedup.

### Saturated W4 follow-up

The [W4 follow-up](https://github.com/vinli0921/vTSFM/issues/121) replayed the
archived MetroPT trace on one A100-SXM4-40GB at `e3cef7c8`. It offered 100
two-series C512/H1024 requests at 1 ms intervals. Each mode used a fresh server
with four slots, a 16-row cap and a 128-request queue, vLLM 0.33.0, Torch
2.14.0+cu130, eager FP32 and TF32 off. Each server completed 100 untimed W4
warmup requests and drained before timing. The second rotation reversed the
first. This table pools the two timed runs per mode. Latency runs from the
scheduled arrival through HTTP response decoding, including client dispatch lag.

| Serving mode | Requests/s | p95 offered latency | p99 offered latency | NVML sampled peak |
| --- | ---: | ---: | ---: | ---: |
| Whole forecast | 10.024 | 9.359 s | 10.028 s | 2,236.56 MiB |
| Continuous, grouping off | 8.360 | 11.597 s | 12.010 s | 2,292.56 MiB |
| Continuous, one-step grouping | 10.440 | 9.194 s | 9.564 s | 2,364.56 MiB |

Grouping lifted continuous throughput 24.9% and finished 4.2% above whole
forecasting, with 128 MiB more sampled residency than whole forecasting.
Repeating the whole-versus-grouped comparison with three sequential W4 warmups
per server, as in the original quantile-assembly run, gave 10.077 versus
10.463 requests/s across two reversed runs (+3.8% for grouping). All 1,000
timed requests completed with all nine quantiles within `atol=rtol=1e-4` of
independent native; the maximum absolute error was `1.67e-6`. Grouping remains
opt-in. A single run of the separate `benchmarks.continuous` harness with
100 warmups gave 10.271 requests/s for whole forecasting and 10.211 for
grouped continuous. The roughly even result limits the W4 lead above to
the matched archived-plan runs. Whole-forecast batching was faster in the
separately measured mixed H96/H1024 workload.

Separate traced replays explain the throughput difference. One-step grouping
held admission once and reduced prefill calls from 50 to 26 and decode calls
from 200 to 176. Average owners per prefill rose from 2.00 to 3.85.
Mixed-position decode calls fell from 150 to 6. The grouped call counts match
the earlier quantile-assembly benchmark. The block scheduler and stepper
sources are unchanged between that benchmark and this replay.

### Matched eager results

The 2026-11-11 A100 comparison used main model code `045bd2e7` versus the
standalone decoder `b9fffd25`. Baseline checkout `05e08893` adds only the same
measurement patch used by the candidate. The whole-forecast runtime was unchanged.
Both sources used FP32 eager execution, TF32 disabled, four slots, eight fused
logical series, queue limit 128 and four host threads. No Torch compilation was
requested; Dynamo graph and frame counters stayed zero.

Saturation offered identical two-series C512/H1024 AssetOps requests every 1 ms.
Source order was baseline/candidate/candidate/baseline, reversing serving-mode
order between repeats; every mode used a fresh server. Each point completed
100 untimed concurrent warmups, drained engine and worker state, then completed
100 timed requests. All 800 timed requests and 800 warmups completed with zero
failures or rejections. Timing covered HTTP submission through JSON decode;
startup, warmup, numerical checks and allocator RPCs were outside timing.

| Source and mode order | Whole requests/s | Continuous requests/s | Continuous / own whole |
| --- | ---: | ---: | ---: |
| Baseline 1, whole then continuous | 5.183 | 2.345 | 0.452 |
| Candidate 1, continuous then whole | 5.200 | 6.028 | 1.159 |
| Candidate 2, whole then continuous | 5.094 | 5.838 | 1.146 |
| Baseline 2, continuous then whole | 5.179 | 2.407 | 0.465 |

On this workload, candidate continuous throughput was **2.57× and 2.43×** the
baseline continuous throughput, and **15.9% and 14.6%** above its own whole
control. The unchanged whole path varied from 5.09 to 5.20 requests/s; that
variation is not attributed to the block changes. These are repeated homogeneous
sensor queries, not a general performance or forecast-accuracy benchmark.

The four pre-timing case shapes passed cross-source numerical comparison at
`rtol=atol=1e-4`; independent native checks are described above. Timed responses
were checked for HTTP success, request IDs and series counts, without numerical
comparison inside timing. Source checks, exclusive GPU occupancy, warmup/drain
checks and owned-process cleanup passed for all four jobs.

The [November 7 measured baseline](baselines/2026-11-07-continuous/README.md)
records the first complete 900-request comparison of the original block path.
That historical implementation was slower than whole-forecast batching under
homogeneous saturation; it does not measure the decoder described here.

## Experimental Moirai quantile rounds

Moirai can opt into the same synchronous V1 worker, scheduler and block pooler.
The research switch is required in addition to ordinary continuous batching.

```bash
VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS=1 ./scripts/serve.sh --adapter moirai2 --continuous-batching
```

Moirai uses eager FP32, upstream attention, four slots by default and up to eight
active univariate rows in total. The scheduler reserves whole-horizon work under
the ordinary Moirai admission limits. Each virtual marker represents 64 forecast
samples (four patches of 16). The first native module call processes one trajectory
per series. Each subsequent round processes nine per series, then reduces all 81
quantile candidates and feeds the nine resulting trajectories back. The scheduler
can interleave requests between rounds. For each request the model executes rows
grouped by true history length, exactly as in the native reference. Concatenating
rows from independent requests changed FP32 native quantiles over 16 recursive
rounds on the A100, including for equal-length inputs. This prototype therefore
keeps model calls isolated per owner.
There is no attention KV state. Requests own their expanded targets, masks and
output buffers until completion or cancellation. This mode is experimental.
Ordinary Moirai serving still runs complete forecasts. The [A100 benchmark](baselines/2026-11-25-moirai-forecast-blocks/README.md) reports throughput, p95 latency, memory and native parity for both modes.

In the pinned Linux Moirai environment, exercise native parity without occupying
a GPU, or run the HTTP lifecycle and maximum-shape check on an idle A100:

```bash
CUDA_VISIBLE_DEVICES='' VTSFM_MOIRAI_BLOCK_CHECKPOINT=cpu NVIDIA_TF32_OVERRIDE=0 \
  PYTHONPATH=src:tests:. .venv-moirai2/bin/python -m pytest -q tests/test_moirai_stepping.py
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_MOIRAI_CONTINUOUS=1 NVIDIA_TF32_OVERRIDE=0 \
  PYTHONPATH=src:tests:. .venv-moirai2/bin/python -m pytest -q tests/test_moirai_continuous.py
```

The existing open-loop replay accepts `--adapter moirai2`. For example, use the
same prepared MetroPT fixture and reverse the order of `--modes` on a repeat.
The independent-native lifecycle test and the untraced HTTP replay answer
different questions. Benchmarks exclude startup and record failures.

```bash
VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS=1 PYTHONPATH=src:. .venv-moirai2/bin/python -m benchmarks.continuous \
  --adapter moirai2 --data-dir data/model-integration --output results/moirai-block-a \
  --modes whole,continuous --scenarios saturated,bursty --requests 100 --queue-limit 128
```

## Experimental Toto decode blocks

Toto 2 uses the same synchronous vLLM V1 bridge. Each marker represents one
native decode block of up to 768 forecast points (24 patches of 32). Horizons
from 1 to 768 finish in one worker turn. Horizons from 769 to the public limit
of 1,024 use two turns, with a scheduling boundary between them. The stepper
retains the request's native decode state and uses the first block's median
feedback for continuation.

```bash
./scripts/setup.sh --adapter toto2
VTSFM_EXPERIMENTAL_TOTO_BLOCKS=1 \
  ./scripts/serve.sh --adapter toto2 --continuous-batching
```

This path uses eager FP32 with TF32 disabled and the standard Toto admission
limits of four scheduled requests and 16 active numerical rows. Compile mode,
reduced precision and TimesFM prefill grouping require separate qualification.
`POST /pooling` returns the same requested quantiles and item IDs after the
final block. Ordinary Toto serving still executes whole forecasts.

Set `VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH=1` with the block flags above to
replay both worker turns for B2/C512/H1024 requests with two complete histories.
The first matching request captures both phases after warming them in the
worker. Eager FP32 and stride-aware unit scaling preserve the native operator
sequence. The worker keeps one graph workspace and copies only the live KV
prefix between that workspace and each request's private cache. Each request
also owns its continuation validity mask. Shorter, ragged, and other shapes
use the eager block implementation. The `--toto-forecast-graph` option
selects the whole-forecast worker and requires a separate launch.

Run the direct checkpoint and HTTP lifecycle tests on the idle A100 in the
pinned Linux Toto environment:

```bash
CUDA_VISIBLE_DEVICES=0 VTSFM_TEST_ADAPTER=toto2 VTSFM_TEST_PRECISION=fp32 \
  VTSFM_FORECAST_EXECUTION=eager VTSFM_PRECISION=fp32 NVIDIA_TF32_OVERRIDE=0 \
  .venv-toto2/bin/python -m pytest -m gpu -q tests/test_toto_stepping.py
CUDA_VISIBLE_DEVICES=0 VTSFM_RUN_TOTO_CONTINUOUS=1 NVIDIA_TF32_OVERRIDE=0 \
  .venv-toto2/bin/python -m pytest -q tests/test_toto_continuous.py
```

Add `VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH=1 VTSFM_TOTO_FAST_UNIT_SCALING=stride-aware`
to both test commands for replay, ownership, and fallback coverage.

### A100 Toto block replay results

The three arms used the same AssetOpsBench compressor histories, arrival
plans, four scheduling slots, FP32, and stride-aware scaling. The saturated
case offered B2/C512/H1024 requests one millisecond apart. The mixed burst
combined H128, H129, H513, and H1024 requests. The table pools 200 timed
requests per cell from two opposite server orders. p95 is measured from
the scheduled offer through HTTP response decoding.

| Workload | Whole fusion req/s · p95 | Eager blocks req/s · p95 | Graph-backed blocks req/s · p95 |
|---|---:|---:|---:|
| Saturated H1024 | 26.44 · 3.51 s | 7.19 · 13.45 s | 37.95 · 2.44 s |
| Mixed burst | 12.22 · 6.61 s | 11.75 · 6.89 s | 17.69 · 4.11 s |

Graph-backed blocks used 106 MiB more peak sampled GPU residency than whole
fusion on H1024 and 102 MiB more on the mixed burst. Peak residency increased
by 84 MiB over eager blocks in each workload. Warmup completed graph capture
before timing. Worker counters recorded both graph phases for all 252 eligible
timed requests and eager execution for all 148 other requests in the graph arm.

All 1,200 timed and 240 warmup responses across the three arms passed
independent native CUDA parity at `atol=rtol=1e-4`. The 49 direct tests and two
HTTP lifecycle tests passed, including interleaving, cancellation, changed
histories, and replay after ragged fallback. These results cover runtime
revision `7a5e8a67` on an A100-SXM4-40GB with vLLM 0.33.0 and Torch 2.14.0+cu130.

### Matched Toto whole-forecast CUDA Graph control

The follow-up at `d9f623cc` replayed the same four sensor cases and exact
offer times using both graph implementations in one checkout. Each fresh
HTTP server had four scheduling slots, queue limit 128, eager FP32, TF32 off,
and stride-aware scaling. Each arm completed 20 offered warmups per workload
before timing 100 requests. The second rotation reversed the server order.

The historical fusion row cap was eight. The matching whole-forecast graph
arm used `--toto-forecast-graph 2 512 1024` with that cap. Two additional
whole-forecast arms used a two-row cap, one with replay and one with eager
execution. A compatible B2 request can fill that cap on its own, so another
B2 request cannot change the model-call shape. All other launch and workload
settings are shared.

Each cell pools 200 timed responses. Latency is measured from the scheduled
offer through HTTP response decoding. NVML peaks are sampled device residency.

| Toto serving mode | Fusion cap | Saturated H1024 req/s · p95 · peak NVML | Mixed burst req/s · p95 · peak NVML |
|---|---:|---:|---:|
| Whole fusion, eager | 8 rows | 26.68 · 3.48 s · 2,573 MiB | 13.02 · 6.19 s · 2,577 MiB |
| Whole fusion, graph | 8 rows | 27.50 · 3.37 s · 2,667 MiB | 18.65 · 3.78 s · 2,667 MiB |
| Block scheduling, graph | 8 rows | 37.22 · 2.51 s · 2,679 MiB | 17.00 · 4.40 s · 2,679 MiB |
| Whole forecast, graph | 2 rows | 43.59 · 2.12 s · 2,539 MiB | 19.43 · 3.62 s · 2,539 MiB |
| Whole forecast, eager | 2 rows | 7.31 · 13.18 s · 2,451 MiB | 12.17 · 6.66 s · 2,451 MiB |

With an eight-row cap, larger fused calls often bypassed the fixed B2 graph.
The whole-forecast graph ran twice in the saturated replay and 38 times for
52 eligible requests in the mixed replay. Block replay ran both graph phases
for all 200 and 52 eligible requests, respectively. The two-row whole-forecast
graph also replayed every eligible request. It served 17.1% more requests/s on
saturation and 14.3% more on mixed traffic than graph-backed blocks, with
140 MiB less peak NVML residency on both replays. At the shared eight-row cap,
blocks led saturation and whole-forecast replay led the mixed burst.

All 2,000 timed requests and 400 warmups passed independent native parity at
`atol=rtol=1e-4`. Each server drained before timing and released its owned
processes afterward. The archive on the shared A100 is
`~/vtsfm106-toto-matched.2Guiig` and includes the exact source, replay driver,
per-request evidence and `verified-summary.json`.
