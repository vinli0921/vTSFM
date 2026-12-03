# Manual GPU model validation

Run this suite on a Linux NVIDIA GPU host before merging a model or serving
change. It compares the pinned TimesFM 2.5, Toto 2, and Moirai 2.0 native GPU
forecasting paths with the vTSFM HTTP path. Three profiles share model lifecycle,
workloads, revision metadata, resource refusal, and cleanup:

| Profile | Purpose | Typical trigger |
| --- | --- | --- |
| `integration` (default) | Native/vLLM numerical and HTTP correctness | Serving/model PRs |
| `accuracy` | Observed-label MAE, MASE, SQL and seasonal-naive comparison | Model/precision/approximation changes |
| `performance` | Matched HTTP throughput, p50/p95, and sampled GPU memory | Optimization experiments |

The runner is manual. It does not start a cloud VM, connect over SSH, install
drivers, or configure a GitHub Actions runner. CPU Actions checks continue to
run separately. Optional Modal contract checks, when available, exercise a
different boundary and do not replace these model/checkpoint checks.

## Prepare the selected model environments

Use a checkout of the commit you intend to test and an idle GPU with a free
loopback port. The driver must already support CUDA. Install each model's pinned
dependencies with the existing setup script:

```bash
./scripts/setup.sh --adapter timesfm25
./scripts/setup.sh --adapter toto2
./scripts/setup.sh --adapter moirai2
```

These create `.venv-timesfm25`, `.venv-toto2`, and `.venv-moirai2`. The integration
runner uses each selected environment's Python; it does not require the CPU
`.venv`. Model checkpoints may download during the first test and need network
access, disk space, and time. Keep caches and weights outside Git.

## Run all models or one adapter

```bash
./scripts/test-models.sh --gpu 0 --port 18001
```

By default the runner checks `timesfm25`, `toto2`, and `moirai2` sequentially. It
validates that all selected environments exist before launching any tests. A
missing dependency or unavailable GPU is a failure, not a skipped success.

For one model or an explicit output directory:

```bash
./scripts/test-models.sh --adapter toto2 --gpu 0 --port 18001 \
  --output results/model-integration/toto-before-change
```

Use `--forecast-execution compile` to exercise the experimental neural compiler
in any profile. Native references and the native HTTP backend stay eager; saved
evidence records the per-backend mode. Compile integration also adds the
retained-shape/full-horizon regression described in
[compiled execution](compiled-execution.md), along with the recorded current-stack
correctness checks. Performance comparisons remain manual.

`--gpu` is a numeric physical GPU index, used consistently for CUDA visibility
and GPU availability checks. The runner sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
FP32/TF32 controls, and four CPU threads. Use a different free port if needed.
It never stops an existing server or another person's GPU workload to make a
test pass. Cancellation should release only test-owned processes; inspect the
saved logs if a run is interrupted.

The default output is a new
`results/model-integration/<UTC timestamp>-<short commit>/` directory. Existing
output directories are refused so previous evidence is preserved. Relative
`--output` paths resolve from the directory where you invoked the runner;
absolute paths and paths containing spaces are supported. The default `results/`
tree is ignored by Git; keep custom artifacts out of commits as well.

## What the test exercises

For each adapter, its native reference runs in a separate subprocess on the
selected GPU, then releases GPU resources before the vLLM server starts. The
test sends numerical requests to the actual HTTP endpoint and compares returned
forecasts with the reference using matching inputs, checkpoint revision, CUDA
device, FP32 settings, horizon, quantiles, and model options. Model-specific
normalization, padding, decoding, and quantile semantics remain part of the
reference behavior.

The integration profile sends six requests per model, in order:

1. One 128-point history, a 17-point forecast, and quantiles 0.1/0.5/0.9.
2. Two unequal histories of 97 and 163 points, a 33-point forecast, and only
   quantiles 0.2/0.8, checking padding, item IDs, and channel selection.
3. A longer forecast: 256 points for TimesFM, 800 for Toto, and 160 for Moirai,
   with all nine quantiles. Toto's case exceeds its 768-point decoding block.
4. The first request repeated after the horizon and batch shape changes.
5. Two additional pinned AssetOpsBench cases, each with two observed sensor
   histories of 128 points and 32 fully observed future labels. All nine quantiles
   are checked. Sensor windows share one compressor; they are not independent assets.

The first profile run prepares the pinned MetroPT fixture in `data/` when absent,
using the existing preparer and its source checksum. Use `--data-dir DIRECTORY`
for a different prepared cache. Existing corrupt or inconsistent data is rejected,
not silently replaced. Input histories may contain the documented causal forward
fill; held-out accuracy labels exclude those imputed rows.

The initial numerical tolerance is `rtol=1e-4`, `atol=1e-4`. Treat that as a
provisional threshold until the tests are validated on the target GPU; do not
silently loosen it to obtain a pass. A native-reference comparison establishes
parity for the tested settings. It does not independently establish forecast
accuracy, safe new batching semantics, or throughput/latency improvements.

Known FP32 sources of served-vs-native difference (#85, A6000 probe): vLLM builds models on CUDA, whose rotary `cos`/`sin` tables differ from the official CPU-built ones by up to one ulp. That alone moved Toto by 9.2e-5 and Moirai by 2.1e-4 on a ~1e4-scale signal; all adapters now rebuild those tables on CPU, and a single served request then matches native bit for bit. The remaining source is batch composition: the same row forecast alone or with neighbours differs by about 1e-4 (Toto) to 4e-4 (Moirai) in native and served alike, because FP32 CUDA kernels change with batch shape. Size any magnitude-aware floor (#71) from that batch effect, not from construction drift.

The GPU fixture checks availability and owns cleanup of its reference and server
processes. Ordinary adapter failures are logged and the runner attempts the
remaining selected adapters; its final exit status is nonzero if any adapter or
log write failed. An interrupt stops the run rather than starting another model.
The wrapper forwards cancellation to its own pytest process so the fixture can
clean up its GPU children, allows up to 90 seconds for that cleanup, and drains
its logger. If cleanup exceeds the deadline, it terminates the owned test/logger
processes and reports a failure; inspect the cleanup records before using the GPU
again. It never signals unrelated workloads.

The underlying command for each environment is:

```bash
VTSFM_TEST_ADAPTER=toto2 .venv-toto2/bin/python -m pytest -m gpu \
  tests/test_model_integration.py -q -s --junitxml /new/output/junit.xml
```

Prefer `scripts/test-models.sh` for normal use: it also sets the physical GPU
index, port, output path, precision controls, and checkout import paths expected
by the fixture.

## Review the saved evidence

Each adapter directory contains:

- `pytest.log` and `junit.xml` for the test outcome.
- `run.json` for provenance, comparison error statistics, final status, and the
  GPU availability check after cleanup.
- `native.json` / `native.log` and `vllm.log` for reference and server diagnostics.
- Numbered request/response artifacts and owned-process/cleanup records.

The top-level `summary.tsv` records the adapter, pytest exit code, and log-write
exit code. A printed summary alone is not evidence of a pass: inspect all exit
codes and numerical comparisons.

The JSON evidence records the full source commit, dirty working-tree state,
dependency/checkpoint versions, GPU/runtime settings, and comparison results.
Run from a clean, committed checkout for reviewable pre-merge evidence. If testing
uncommitted edits, retain that fact and the diff with the results. Link the
artifacts and source commit in the implementation PR; rerun after relevant code,
pin, precision, or configuration changes.

This documents a manual pre-merge practice. It is not an automatically enforced
branch-protection gate, and CPU test success does not substitute for a completed
GPU model run.

## Accuracy profile

The built-in accuracy slice evaluates five chronological AssetOps cutoffs with
all seven channels. It compares native, vTSFM, and seasonal-naive forecasts:

```bash
./scripts/test-models.sh --profile accuracy --gpu 0
```

MAE and MASE use the 0.5 quantile as the point forecast, not an invented mean.
SQL averages pinball losses over quantiles 0.1 through 0.9 and scales using
seasonal differences from the input history only. Missing future observations
are masked. Zero or insufficient seasonal scales produce explicit null scaled
scores and counts; they do not become successful zero-error observations.
`accuracy.json` retains per-series results and served-minus-native differences.
The seasonal-naive comparison repeats the previous season deterministically at
every quantile; it is not the probabilistic baseline from a published leaderboard.
Current exact paths require native numerical parity; there is no requirement
that a foundation model beat seasonal naive on every small case. Approximate
execution needs a separately justified quality budget, not silently relaxed tests.

For a broader custom smoke slice, prepare pinned data with optional
[`fev`](https://github.com/autogluon/fev) 0.10.0 in the CPU environment:

```bash
./scripts/setup.sh --cpu --evaluation
.venv/bin/python -m benchmarks.prepare_data --output data
.venv/bin/python -m benchmarks.model_evaluation prepare --data-dir data \
  --fev --output data/accuracy-fev.json
./scripts/test-models.sh --profile accuracy --cases data/accuracy-fev.json --gpu 0
```

The optional manifest adds M4 hourly, electricity hourly, and solar hourly:
two rolling windows with up to eight finite univariate series per task. The
dataset revision and configuration are pinned in `benchmarks/fev_smoke.json`;
the manifest freezes the selected IDs, cutoffs, context limits, targets, and
seasonality. No covariates or jointly modelled multivariate tasks are implied.
This is a documented subset for regression checks, not a full fev-bench or
GIFT-Eval score. Keep fev preparation in the CPU environment so it does not
change the three model environments' dependency baselines.

### AssetOps signals

`benchmarks/assetops_sources.json` pins every AssetOpsBench sensor file used
here (commit and SHA256) and names the signals built from them. The default
signals are Chiller 6 supply temperature and condenser water flow, MetroPT oil
temperature and motor current, and hydraulic `PS1` pressure. `prepare_data`
prepares MetroPT by default. `--assetops-signals` also fetches the files used
by the named signals. It verifies and reuses any requested files already in
`data/source/`. Add `--assetops-checkout PATH` to copy missing files from a
local AssetOpsBench checkout. Use `--source-file PATH` to prepare only MetroPT
offline from a verified local copy. To evaluate another `iot/*.json` signal,
pin its file and add a signal entry.

```bash
.venv/bin/python -m benchmarks.prepare_data --output data --assetops-signals
.venv/bin/python -m benchmarks.model_evaluation prepare --data-dir data \
  --assetops-signals --output data/accuracy-signals.json
./scripts/test-models.sh --profile accuracy --cases data/accuracy-signals.json --gpu 0
```

Each signal becomes one case: five forecast origins, by default C512/H96,
whose whole horizon was recorded. Readings are placed on the signal's time
grid (15 minutes for Chiller 6, hourly for MetroPT) or one slot per hydraulic
cycle. Missing history slots are causally forward-filled. The case provenance
records their positions and counts for each window. Every scored future slot
is observed. Seasonality is 96, 24 and 1 respectively.
Hydraulic cycles have no calendar meaning, so its seasonal naive is last-value
naive and its MASE scale is the one-cycle change; compare models with each
other and with naive there, not with 1.

An accuracy run writes `accuracy_table.md` and `accuracy_table.csv` after the
selected adapters finish. The tables summarize all available scores from the
run, including native MAE, MASE and SQL per model and signal, seasonal-naive
scores, counts of scaled and zero-scale series, and the largest
served-minus-native SQL difference, plus the share of each signal's history
that was forward-filled. Combining runs at different precisions produces a
model × signal × dtype table with model spread and reduced-precision deltas.
`--scale observed` re-expresses MASE and SQL over seasonal pairs whose two
history values were both recorded, so forward-filled runs cannot shrink the
scale. It rescales the saved scores exactly from the run's `cases.json`; no
rerun is needed. `score_forecasts(..., scale="observed")` applies the same rule
when scoring directly.

```bash
python3 -m benchmarks.accuracy_table results/model-accuracy/FP32_RUN \
  results/model-accuracy/BF16_RUN --output results/accuracy-signals
```

SQL is the harness's quantile approximation of a scaled CRPS. Windows come from
one asset per signal and are correlated; treat the table as evidence about
these signals, not a model ranking.

An accuracy run scores every usable case before exiting with a nonzero status
for any parity failure. The table marks affected signals. In the
[November 14 baseline](baselines/2026-11-14-assetops-signal-accuracy/README.md),
Toto with its legacy scaling shim and Moirai exceeded the `rtol=atol=1e-4`
gate on condenser water flow. Forecasts near zero in a series reaching about
10,000 differed from native by a few FP32 rounding steps. Toto's
[stride-aware default](precision.md#toto-inference-unit-scaling) passed the
five-signal eager FP32 check on the A100.

## Performance profile

```bash
./scripts/test-models.sh --profile performance --gpu 0 \
  --batches 1,4 --contexts 128,512 --horizon 96 --clients 1,4 \
  --requests 100 --warmups 5
```

Each model runs a native HTTP service and vLLM sequentially on the same GPU and
loopback port. Both receive identical pre-encoded numerical payloads and return
the requested quantiles and item IDs. Native execution calls the official model
directly, formats its arrays without an artificial JSON round trip, and permits
one active forecast, matching the current vLLM `max_num_seqs=1` baseline.
Concurrency means outstanding HTTP clients; it does not imply live cross-request
batching. Numerical checks, including a concurrent parity burst, happen outside
the timed measurement. Startup and model downloads are excluded; warmups finish
before measurement and NVML sampling.

`performance.json` and individual `points/` files retain latencies, failures,
request/series throughput, and memory samples. Throughput is successful completions
divided by total wall time under concurrency. A failed request invalidates a
point's throughput; queued requests stop, and interrupted runs retain partial
samples. Memory is NVML whole-device residency sampled every 20 ms, which can
miss short peaks; it is not Torch allocated/reserved memory.

Fewer than 100 measured requests is labelled `smoke_only`; it verifies the
harness rather than a paper result. Repeat independent runs on an idle GPU and
counterbalance `--backend-order native,vtsfm` with `--backend-order vtsfm,native`
before interpreting speed differences. No performance threshold blocks merging
automatically. The older `benchmarks.run` Chronos comparator remains unchanged;
this profile supplies the matched HTTP path for these three adapters.

### Compact request payloads

`--payload b64` (any profile) sends each equal-length case as the compact
`inputs_b64` request form described in the README, to both the native and vLLM
servers. Ragged cases stay JSON lists. Native references and parity checks still
use the original lists. Every check, point and `performance.json` records the
`payload_form` it sent; performance points also record `payload_bytes`.
Encoding happens before the timed samples. The default is `--payload json`.

To compare the two request forms ([#73](https://github.com/vinli0921/vTSFM/issues/73)),
run one point per invocation so each point gets fresh servers, in ABBA order
(`json`, `b64`, `b64`, `json`). Requests above an adapter's row limit are
rejected before submission, so a 64-series workload is four 16-row requests for
TimesFM and Toto, and eight 8-row requests for Moirai:

```bash
# W2: 64 series, C2048, H96. Repeat per adapter, with these --batches/--clients:
#   timesfm25 or toto2: --batches 16 --clients 4;  moirai2: --batches 8 --clients 8
for payload in json b64 b64 json; do
  ./scripts/test-models.sh --profile performance --adapter toto2 --gpu 0 \
    --batches 16 --contexts 2048 --horizon 96 --clients 4 \
    --requests 100 --warmups 5 --payload "$payload"
done
# W1: batch 1, C2048, H96. It checks that small requests do not regress.
for payload in json b64 b64 json; do
  ./scripts/test-models.sh --profile performance --adapter toto2 --gpu 0 \
    --batches 1 --contexts 2048 --horizon 96 --clients 1 \
    --requests 100 --warmups 5 --payload "$payload"
done
```

Compare vLLM points across payload forms at matching settings. The native
server's own point is a reference for each form, not part of this comparison.
Parity for both forms: `--profile integration --payload json` and
`--profile integration --payload b64`.

Measured on the reference A100 at `2ecec16` (eager FP32, ABBA, 100 requests per
point): with one client, base64 cut vLLM W2 p50 by 9.8% (Toto), 8.8% (TimesFM)
and 7.8% (Moirai, 8-row requests), while repeat JSON points differed by at most
2.3%. With four concurrent clients the vLLM change stayed under 1%, because one
request's parsing overlaps other requests' GPU work. W1 did not change
measurably (under 1%), and W2 payloads are about 71% smaller. Add `--clients 1`
to the W2 loop above to reproduce the single-client points.
