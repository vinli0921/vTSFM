# vTSFM usage guide

Setup, serving, benchmarking and extension details. The [README](../README.md) gives the course project summary.

vTSFM serves time-series foundation models through vLLM’s `POST /pooling`
endpoint. TimesFM 2.5, Toto 2 313M, and Moirai 2.0 small share a numerical
request format, device-resident forecasting, and optional cross-request batching
on vLLM 0.33 V1. Chronos-2 remains the default CLI selection and has a separate
vLLM 0.16 environment for reproducing the [original baseline](baselines/2026-10-20/README.md).

| Adapter | Serving behavior on `main` |
| --- | --- |
| `timesfm25` | Batches the normal and sign-flipped decodes together. Supports opt-in [forecast-block continuous batching](continuous-batching.md) and a separate [fixed-shape CUDA graph mode](timesfm-graph-serving.md). |
| `toto2` | Uses the upstream 768-point decode block and bypasses unit-scaling autograd wrappers during inference. [Toto optimization and A100 results](https://github.com/vinli0921/vTSFM/pull/94) |
| `moirai2` | Reuses forecast wrappers for the two most recent context-width and horizon pairs on the same model and device. Each request supplies fresh inputs. [Moirai optimization and A100 results](https://github.com/vinli0921/vTSFM/pull/93) |

The [feature tracker](https://github.com/vinli0921/vTSFM/issues/87) and
[experiment tracker](https://github.com/vinli0921/vTSFM/issues/101) link to active work and measurements.

## Get started on a CPU

Clone the repository and set up the CPU environment.

```bash
git clone https://github.com/vinli0921/vTSFM.git
cd vTSFM
./scripts/setup.sh --cpu
./scripts/doctor.sh --cpu
.venv/bin/python -m pytest -m 'not gpu'
```

Setup creates a `.venv` inside this checkout. It uses an existing `uv` or
bootstraps a versioned copy into `.tools/`; it does not change shell profiles.
CPU mode supports tests, data preparation, and report generation. It does not
install Torch/vLLM or run model inference. Python CLI help is available without
loading CUDA:

```bash
.venv/bin/python -m vtsfm.cli --help
.venv/bin/python -m vtsfm.cli adapters
.venv/bin/python -m vtsfm.cli serve --adapter chronos2 --dry-run
.venv/bin/python -m benchmarks.run --help
```

`adapters` prints JSON metadata without loading Torch, vLLM, or model packages.

Optional [Modal GPU checks](gpu-testing.md) run CUDA contract tests on relevant
same-repository pull requests and on demand.
Set up the documented credit/spend limits and repository secrets before enabling
the workflow. Full-model validation and benchmarks remain manual.

## Serve on a GPU

Use a Linux machine with an NVIDIA GPU and a compatible NVIDIA driver. The
reference machine has an A100-SXM4-40GB and driver 595.91.07. TimesFM, Toto, and
Moirai use CUDA 13.0 Torch binaries; the Chronos baseline uses CUDA 12.8. Setup
does not install or change drivers. Model downloads need network access and disk
space; keep weights outside Git. On Columbia's Insomnia cluster, whose drivers
predate CUDA 13, follow [the Insomnia setup guide](insomnia.md).

For TimesFM, Toto, or Moirai, use the [adapter-specific setup below](#timesfm-25-toto-2-and-moirai-20).

### Chronos-2 baseline

```bash
./scripts/setup.sh
./scripts/doctor.sh
./scripts/serve.sh --adapter chronos2 --backend vtsfm --port 8001
```

From another terminal in this checkout:

```bash
./scripts/request.sh http://127.0.0.1:8001
```

The [example request](../examples/request.json) contains clearly identified
synthetic numerical smoke-test inputs. It is separate from benchmark sensor
data. Serving uses `POST /pooling` and binds to loopback by default.

Choose one backend per server process:

```bash
./scripts/serve.sh --backend chronos2 --port 8001
./scripts/serve.sh --backend native --port 8001
```

`--backend upstream` selects the chosen adapter's upstream plugin; `chronos2`
remains an equivalent name for the first adapter's comparator.

Stop the previous server before starting another. `vtsfm` selects this project's
adapter, `chronos2` selects the pinned community adapter, and `native` uses the
official Chronos pipeline behind the same HTTP request/response boundary.
`--adapter` selects the model family independently of `--backend`; it defaults to
`chronos2`, so existing commands keep their behavior. The additional adapters
use the smaller numerical contract described below.

## TimesFM 2.5, Toto 2, and Moirai 2.0

Each adapter has its own Linux GPU environment. Start a TimesFM server in one
terminal, then send the example forecast request from a second terminal.

```bash
./scripts/setup.sh --adapter timesfm25
./scripts/serve.sh --adapter timesfm25 --backend vtsfm --port 8001
```

```bash
curl --fail-with-body -H 'Content-Type: application/json' \
  --data-binary @examples/timesfm25.json http://127.0.0.1:8001/pooling
```

Replace `timesfm25` with `toto2` or `moirai2` for the other adapters. These use
`--backend vtsfm`; the serving CLI's `--backend native` and the older
`benchmarks.run` comparator remain Chronos-specific. The manual performance
profile below provides a native HTTP baseline for these three adapters.

Inputs are finite univariate `target` arrays with optional `item_id`; separate
inputs are independent series. Parameters are `prediction_length` (1–1024) and
`quantile_levels` (unique increasing tenths from 0.1 through 0.9). Responses contain
the requested quantiles and item IDs, without a synthetic `mean` field. Covariates,
cross-learning, and multivariate targets are rejected. Context limits are 8192 for
TimesFM/Toto and 7168 for Moirai, reserving room for the prediction horizon.

Equal-length series can instead be sent in one optional compact field, which
avoids building one Python float per observation while the request is parsed
([#73](https://github.com/vinli0921/vTSFM/issues/73)). JSON lists remain the
default; send either `inputs` or `inputs_b64`, not both:

```python
import base64
import numpy as np

targets = np.asarray([[1.0, 2.5, 3.0], [4.0, 5.0, 6.0]], dtype='<f4')  # [rows, width]
data = {'inputs_b64': {'data': base64.b64encode(targets.tobytes()).decode('ascii'),
                       'shape': list(targets.shape), 'item_ids': ['a', 'b']},  # item_ids optional
        'parameters': {'prediction_length': 96}}
```

`data` holds little-endian FP32 values in row-major order. Values must be finite
(there is no missing-value encoding, as with JSON lists), and the same context,
admission and error rules apply. Ragged series stay on JSON lists. Responses are
unchanged. `vtsfm.adapters.forecast.encode_inputs_b64` builds this object from
lists using the server's own FP32 cast.

TimesFM keeps histories and forecast tensors on the model device and uses the
pinned upstream decoder. It preserves the reference normalization, continuous
quantile head, flip invariance, positivity, and crossing correction.
Toto uses 768-point block decoding and defaults to stride-aware unit scaling.
Set `VTSFM_TOTO_FAST_UNIT_SCALING=0` for upstream scaling or `=1` for the legacy
inference shim. See [Toto inference unit scaling](precision.md#toto-inference-unit-scaling).

Moirai uses [optimized univariate attention](moirai-attention.md) for eager
FP32 whole forecasts. It keeps the learned bias and native attention layout
and shares masks and rotary lookups. For the original uni2ts attention, set
`VTSFM_MOIRAI_ATTENTION=upstream`. See the [execution settings](compiled-execution.md#moirai-attention-and-precision).

The shared IO also supports sequential offline `LLM.encode({'data': payload},
pooling_task='plugin')` calls. See [request lifecycle](request-lifecycle.md)
for supported inputs, concurrent serving, cancellation, and the manual TimesFM
lifecycle suite. Response metadata travels with each result; IO keeps no pending
request map.

Whole-forecast serving defaults to one scheduled request. To enable
cross-request fusion, start the server with `--max-num-seqs 4 --forecast-batch-rows 8`.
The worker groups compatible series within each adapter’s row and work limits.
The default admission profiles allow up to four scheduled requests. TimesFM and
Toto allow 16 series per request and per model call, and Moirai allows eight.
Use `--forecast-limits FILE` to tighten these limits. The A100 capacity probes
establish the tested envelopes. [Admission policies and A100 measurements](numerical-admission.md)

TimesFM, Toto, and Moirai can opt into up to 16 scheduled requests with
eager FP32. For TimesFM, use stock whole-forecast serving for this profile.
For Moirai's tested mixed workload at 30 offered requests/s, p99 was 673 ms
with four slots and 846 ms with sixteen. See the
[numerical admission guide](numerical-admission.md#wider-eager-fp32-profile).

TimesFM also supports experimental forecast-block continuous batching:

```bash
./scripts/serve.sh --adapter timesfm25 --continuous-batching --port 8001
```

Requests can join and finish between 128-point forecast blocks. The default is
four slots, bounded active numerical work, and 16 waiting/running requests per
API process (overflow: HTTP 503). Final responses are unchanged. See
[continuous batching](continuous-batching.md) for adapter-owned caches, the
pinned V1 scheduler/worker hooks, parity tests, memory measurements and offered-load
benchmarks. The stepper packs prefill and decode KV and assembles all nine
quantiles once at completion. On the archived A100 H1024 burst, it served
10.56 requests/s versus 10.40 for whole-forecast batching. [Workload and six paired runs](baselines/2026-11-20-timesfm-quantile-assembly/README.md)

An isolated [native-attention/KV feasibility experiment](timesfm-native-kv.md)
reuses vLLM's block allocator and Triton backend for TimesFM. It is a manual
in-process prototype, separate from the serving paths above.
The [complete-forecast CUDA graph experiment](timesfm-full-graph.md) compares
fixed-shape dense/paged forecasts with matched eager and captured execution.
The [TimesFM HTTP graph mode](timesfm-graph-serving.md) exposes this experiment
through `/pooling` on a single scheduled slot. The default shape is B2/C512/H1024.
Dense modes also support B5/C512/H96 with separate flip passes through
`--timesfm-forecast-shape 5 512 96`.

`--timesfm-eager-patch-stats` enables experimental fused FP32 prefill statistics
for TimesFM whole forecasts on CUDA SM80. It covers horizon 96 with 1–4 rows
at a padded width of 2048 or 16 rows at a padded width of 7168. Other calls use
the ordinary eager path. It works with whole-forecast cross-request batching.
See the [A100 qualification](https://github.com/vinli0921/vTSFM/issues/111).

Choose fused eager for traffic that includes B16/C7168/H96 (W5) or when startup
capture and resident graph memory are impractical. For sustained C2048/H96
traffic with one to four finite, equal-length histories per model call, the
four-row dense CUDA Graph path in PR #113 captures at startup and replays a
fixed forecast. Ragged and off-shape calls use eager execution while the graph
stays resident. Enable one mode per worker. [PR #113 setup and A100 results](https://github.com/vinli0921/vTSFM/pull/113)

For Toto requests with 2,048 history points and 96 forecast steps, use
experimental fused replay to serve one client and concurrent clients with
the same worker.

```bash
./scripts/serve.sh --adapter toto2 --toto-forecast-graph fused --port 8001
```

The worker enables four slots and a 16-row fusion limit. At startup it
captures a separate CUDA graph for each batch size from one to four rows.
It replays the graph that matches the actual row count. Larger batches,
other context widths and other horizons run eagerly.

Each batch size has its own CUDA stream and memory pool. The worker lock
orders launches on the CPU. Work from different callers can still overlap
on the GPU. [Sharing a pool](https://docs.pytorch.org/docs/2.14/notes/cuda.html#sharing-memory-across-captures)
would require preventing that overlap. See the
[Toto replay comparison](#reproduce-the-toto-replay-comparison) for the
benchmark settings.

To capture only one shape and use less graph memory, specify its dimensions.

```bash
./scripts/serve.sh --adapter toto2 --toto-forecast-graph 5 512 96 --port 8001
```

The three values are the series count, context width, and forecast horizon.
The worker captures one graph at startup and runs other shapes eagerly.

Experimental: `--toto-forecast-graph dynamic` captures graphs while serving
instead of at startup. A call shape (rows, context width, horizon) runs
eagerly twice, then the third call captures its graph inside that request,
which adds the capture time to that one request. While calls arrive back
to back (the worker was idle for less than 20 ms before the call), the
capture waits for an idle moment or for the shape's ninth call, so that
queued requests do not wait behind it. Nearby shapes share a graph
so that captures repeat: rows round up to a power of two (the extra rows
repeat the last series and are dropped), and the width pads to a whole
32-point patch. With `VTSFM_FUSE_CONTEXTS=1` the width also rounds up to a
power of two with unobserved left padding, and with `VTSFM_FUSE_HORIZONS=1`
a horizon up to 768 rounds up to a power-of-two number of 32-step patches and
the output keeps its own steps. These are the same paddings fused calls
already use, so outputs stay within the fusion tolerance, not bit-identical
to an unpadded call.
Rounding stops where the extra rows and patches would cost more than the
saved kernel launches. The worker keeps the 32 most recently used graphs
(`VTSFM_TOTO_FORECAST_GRAPH_LIMIT`, 1 to 64) and closes the least
recently used one to make room. When less than 2 GiB of device memory is free, a
shape due for capture keeps the resident graphs, runs eagerly and is tried
again after the usual eager calls, so graphs do not take memory that other
servers on the GPU need. A capture that runs out of memory leaves its shape
eager for the life of the server. To skip the capture delay inside the first
requests, `VTSFM_TOTO_FORECAST_GRAPH_WARM` lists shapes to capture before the
worker is ready, in the form of the snapshot's `replays_by_shape` (for example
`1x512x128,4x1024x128`), so one run's most replayed shapes can seed the next
launch. Each shape must be one that the dynamic rounding produces for an
admissible request under this server's limits and `VTSFM_FUSE_CONTEXTS` /
`VTSFM_FUSE_HORIZONS` settings; with horizon fusion, for example, a 96-step
graph never replays because 96 rounds up to 128. The list may not repeat a shape
or exceed the graph limit; an invalid list fails at launch. List the most used
shapes first, because the last listed shape is evicted first. Startup captures use
three warmups; below 2 GiB free a shape is skipped, a capture that runs out of
memory leaves its shape eager, and any other error fails the launch. The
snapshot counts them as `startup_captures`. Each live graph captures and replays on a CUDA stream of its own,
reused after eviction, because destroying a graph clears the cuBLAS workspaces
PyTorch caches for its capture stream. This mode has no measured memory envelope yet: each resident
graph holds its own buffers on top of the eager peak, so check peak memory
for your workload before relying on it.

Both modes accept ragged histories through `/pooling`. The widest history
determines the context width. Each graph uses FP32 and stride-aware unit
scaling with TF32 disabled. Its private CUDA memory stays resident until
worker shutdown, including during eager fallback. The graph uses the default
numerical admission ceiling and supports tighter request limits.

Moirai can replay a whole forecast for **five series, 512 history points
per series and 96 forecast steps**.

```bash
./scripts/serve.sh --adapter moirai2 --moirai-forecast-graph --port 8001
```

The worker captures both decoder rounds in one CUDA Graph at startup.
It uses one slot on one GPU, FP32 and optimized univariate attention.
Other shapes and requests with unequal history lengths run eagerly.
The graph stays resident until shutdown.

For one to four concurrent single-series requests with 2,048 history points
and 96 forecast steps, use the experimental fused mode.

```bash
./scripts/serve.sh --adapter moirai2 --moirai-forecast-graph fused --port 8001
```

The worker schedules four slots and allows up to eight rows per model call.
It captures separate CUDA Graphs for one, two, three and four rows at startup.
Partial batches replay at their actual size. Calls with more rows, left padding
or other context lengths or horizons run eagerly. Fused replay requires
univariate attention. The separate `mixed` mode captures 512-point histories
with a 1,024-step horizon and preserves each long request’s original row count.

Leave whole-forecast replay off for block scheduling, compilation or reduced
precision. Captured graphs use GPU memory even during eager fallback.
See [Moirai replay and validation](moirai-attention.md#whole-forecast-replay).

Toto uses Python 3.12.12 and a pinned upstream revision. Moirai keeps its
NumPy 1.26 dependencies and explicitly overrides its Torch
upper bound and vLLM's OpenCV requirement in `scripts/moirai2-overrides.txt`.
These overrides apply only to `.venv-moirai2`; OpenCV vision processing is unused.

If upgrading an existing CUDA 12 model environment, move it aside before
running setup (for example, `mv .venv-timesfm25 .venv-timesfm25-cu128`), or use a
fresh checkout. The CUDA 12 and CUDA 13 wheels can own overlapping files.

Check checkpoint loading, multimodal IO, and parity against the official forecast
on CPU inside a model environment (replace `timesfm25` for the other models):

```bash
CUDA_VISIBLE_DEVICES='' VTSFM_TEST_ADAPTER=timesfm25 \
  .venv-timesfm25/bin/python -m pytest tests/test_forecast_runtime.py -q
```

This downloads the pinned checkpoint. On an idle GPU, the manual suite checks
served forecasts against independent native forecasts on synthetic and pinned
AssetOpsBench cases. Its performance profile measures matched native/vLLM HTTP
throughput, p95 latency, and sampled GPU memory.

```bash
./scripts/test-models.sh --adapter timesfm25 --profile integration
./scripts/test-models.sh --adapter timesfm25 --profile performance --contexts 512 --batches 1 --clients 1,4
```

Use `--profile accuracy` for forecast scoring. [Model integration guide](model-integration.md) · [Multi-signal AssetOpsBench measurements](baselines/2026-11-14-assetops-signal-accuracy/README.md)

`--forecast-execution compile` opts TimesFM, Toto and Moirai into experimental
neural compilation. Eager execution stays the default. See
[compiled execution](compiled-execution.md) for the native numerical
boundaries, manual validation commands and remaining qualification work.

## Reproduce the Toto replay comparison

Use a clean checkout, the [Toto environment](model-integration.md), a cached
checkpoint and an idle GPU. Set `chiller_file` to the pinned
[Chiller 6 file](../benchmarks/engines/workloads.py) from IBM AssetOpsBench.
Choose new output paths for each run.

```bash
export PYTHONPATH=src:tests:.
.venv-toto2/bin/python -m benchmarks.engines.workloads --adapter toto2 \
  --chiller-file "$chiller_file" --out results/toto-cases.json
.venv-toto2/bin/python -m benchmarks.toto_replay_http --gpu 0 \
  --cases results/toto-cases.json --output results/toto-replay
```

The [comparison driver](../benchmarks/toto_replay_http.py) runs native
FastAPI (`fastapi`), eager fusion (`vtsfm`), fixed one-row (`graph1`),
fixed four-row (`graph`) and one-to-four-row replay (`fused`). All vTSFM
runs use four slots and a 16-row limit. Each server handles W1 with one
client, then W3 at 10, 20, 40, 80, 160 and 320 arrivals/s. Three rounds
rotate server order. Each point has three warmups and 100 timed requests.
Use `--smoke` for a short functional check.

The driver checks all nine quantiles against native FP32 at
`atol=rtol=1e-4`. In `summary.json`, throughput includes queue drain.
Latency pools individual replies from submission (W1) or scheduled
arrival (W3). Each request contains one series, so a four-row replay
serves four requests. The driver subtracts warmup counters and checks
each captured size. The separate `benchmarks.toto_graph_http` probe
checks one fixed shape, changed inputs and eager fallback.

## Reproduce the Chronos-2 comparison

Benchmarks require exclusive access to the selected GPU and a free port. The
runner refuses occupied resources, launches its own servers sequentially, and
cleans up only children it owns. It never stops another person's service. Stop
your manually launched server before starting the benchmark, or use a separate
idle GPU machine.

The standard input is the pinned AssetOpsBench MetroPT compressor fixture:

```bash
.venv/bin/python -m benchmarks.prepare_data --output data
./scripts/smoke.sh --backends native vtsfm --port 8001 \
  --data-dir data --output results/smoke-vtsfm
```

Alternatively, `./scripts/smoke.sh --synthetic --output results/synthetic-smoke`
checks the serving path without downloading sensor data. Synthetic inputs are
permitted only for smoke tests and are labeled in run metadata.

For the reference grid and sample counts:

```bash
.venv/bin/python -m benchmarks.run \
  --backends native vtsfm --port 8001 --data-dir data \
  --batches 1 4 16 64 128 --contexts 128 512 2048 4096 \
  --blocks 3 --repetitions 50 --warmups 10 \
  --output results/native-vtsfm
.venv/bin/python -m benchmarks.report \
  --results results/native-vtsfm --output results/native-vtsfm/report
```

Replace `vtsfm` with `chronos2` to measure the community comparator. Each run
compares native inference with one selected plugin. Save each run to a new output
directory. Raw timing samples, payload hashes, configuration, numerical parity
checks, summaries, and GPU memory measurements make comparisons auditable.
Reports retain failed and incomplete configurations.

The current runner sends sequential requests containing batches of univariate
sensor/history windows, with `cross_learning=false`. It does not benchmark live
cross-request batching, grouped or covariate workloads, or concurrent clients.

The fixture has seven analog channels over 5,116 hourly grid positions; 560 rows
are wholly missing. Preparation causally forward-fills those rows, preserves
observed values before conversion to FP32, and records source checksums and every
imputed index. Windows overlap and share one compressor, so a batch of 128 means
128 correlated sensor/history windows. These runs measure inference performance;
they do not establish forecasting accuracy. Context 8,192 is unsupported by this
fixture. See [data and measurement details](architecture.md#benchmark-contract).

## Reproducible runtime pins

FP32 remains the default. TimesFM, Toto and Moirai support TF32 and BF16.
TimesFM BF16 requires independent eager forecasts with the default
`split-linear` layout. See the [precision settings](precision.md).

In the five-signal A100 parity run at `b3b74b0`, Moirai passed in all tested
modes. Toto BF16 passed
all five signals with `VTSFM_TOTO_FAST_UNIT_SCALING=0` and failed all five with
legacy fast scaling (`=1`). TimesFM TF32 passed two of five signals. [Qualification results and remaining work](https://github.com/vinli0921/vTSFM/issues/21)

| Adapter | vLLM | Torch | Torch CUDA runtime | Transformers |
| --- | --- | --- | --- | --- |
| TimesFM 2.5, Toto 2, Moirai 2.0 | 0.33.0 (V1 runner) | 2.14.0 | 13.0 | 5.20.2 |
| Chronos-2 baseline | 0.16.0 (V1 runner) | 2.9.1 | 12.8 | 4.57.6 |

The vLLM release determines the compatible Torch and CUDA binaries. The
forecasting launcher selects V1 because the pinned releases require it for the `plugin` task.
See the [runtime upgrade spike](runtime-upgrade.md) for the A100 results.

The remaining settings for the Chronos-2 baseline are:

| Component | Pin / setting |
| --- | --- |
| Python | 3.11.17 |
| Chronos integration | PR [#473](https://github.com/amazon-science/chronos-forecasting/pull/473), commit `ba47d25a04aedac33af2fb9780609afd54744d5e` |
| Model | `amazon/chronos-2`, revision `29ec3766d36d6f73f0696f85560a422f50e8498c` |
| Execution | FP32, eager; `cross_learning=false`; one outstanding HTTP request |

These pins define a research baseline. A dependency or precision change requires
a separate result set. CPU checks do not verify GPU compatibility or performance.
See the [starter verification record](verification.md) for the initial CPU
and GPU checks.

## Extension boundaries

| Area | Entry points | Responsibility |
| --- | --- | --- |
| Adapter metadata and discovery | `src/vtsfm/adapters/base.py`, `src/vtsfm/adapters/registry.py` | Describe and resolve model families without importing runtimes |
| Chronos-2 model and numerical IO | `src/vtsfm/adapters/chronos2/` | Own model pins, preparation, group semantics, native comparison, and numerical parity |
| Shared batching | `src/vtsfm/batching.py` | Plan compatible prepared rows and route results within adapter-specific limits |
| Forecast-block scheduling | `src/vtsfm/stepping.py`, `continuous_scheduler.py`, `block_worker.py`, `block_pooling.py` | Schedule resumable TimesFM forecasts with request-owned state and bounded intake |
| Plugin integration | `src/vtsfm/plugin.py`, `src/vtsfm/cli.py` | Register lazy targets and select adapter/backend settings |
| Numerical transport and output routing | `src/vtsfm/adapters/multimodal.py`, `transport.py`, `pooling.py`, `src/vtsfm/worker.py` | Preserve request identity and crop per-request forecasts in actual worker slot order |
| Attention experiments | `src/vtsfm/adapters/moirai2/attention.py`, `src/vtsfm/adapters/timesfm25/native_stepping.py` | Shared masks and rotary lookups for Moirai and a TimesFM backend using vLLM’s paged attention |
| Measurement | `benchmarks/`, `src/vtsfm/benchmark_memory.py` | Reproduce native/community/vTSFM comparisons and review raw samples |

The former model, IO, and native module paths remain compatibility shims. To add a
model family, provide its metadata and implementations, register the descriptor,
and validate its preparation and output contract; see
[adding an adapter](../CONTRIBUTING.md#adding-an-adapter).

For serving or performance changes, run relevant CPU checks, reproduce the
untouched GPU smoke comparison on an idle machine when available, and save a
baseline before optimizing.
Assign each proposed optimization a numerical check and a measurable target.
Read [architecture](architecture.md) and [contribution guidance](../CONTRIBUTING.md)
before changing plugin discovery or the serving contract.
See [numerical transport](numerical-transport.md) for the pinned vLLM worker
boundary and the manual checkpoint-free multi-request probe.

Optional [conformal calibration batching](calibration-batching.md) provides
native Toto-2 batching plus an optional AssetOpsBench factory patch.
The external patch must be applied separately; existing recipe calls keep their
original estimator and behavior.

Agents should start with [AGENTS.md](../AGENTS.md); `CLAUDE.md` imports the same
conventions. GitHub Actions runs basic Python lint, CPU tests, shell syntax
checks, and package build/install smoke checks.
Full-model GPU validation, accuracy/performance benchmarks, and deployment remain manual.

## License

Project code is licensed under [Apache-2.0](../LICENSE). Upstream software and
datasets retain their own terms and attribution; see
[third-party notices](../THIRD_PARTY_NOTICES.md). Downloaded sensor data, weights,
virtual environments, and generated run artifacts are not committed.
