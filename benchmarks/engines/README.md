# Cross-engine TSFM benchmark

The Linux A100 comparison covers TimesFM 2.5, Toto 2 and Moirai 2. It runs
one backend at a time and uses pinned independent upstream forecasts as the
numerical reference. Timings use warmed FP32 inference with TF32 off, then
compare every completed nine-quantile response to the reference at
`atol=rtol=1e-4`. The independent in-process arm records model-call time.
Its W3 arm uses a single FIFO worker and records the scheduled-offer latency
separately. HTTP comparisons use the same prepared cases and offer schedules.
The [A100 report](../../docs/baselines/2026-11-29-cross-engine/report.md)
contains qualified results, replay settings, and evidence checksums.

| Workload | Traffic |
| --- | --- |
| W1 | Four Chiller 6 B1/C2048/H96 windows, one outstanding request |
| W2 | Chiller 6 C2048/H96 at each model's highest common admitted request size (TimesFM and Toto B16, Moirai B8) |
| W3 | W1 windows with fixed-count, seeded Poisson offers at 5, 10, 20, 40, 80 and 160 requests/s. Every repeat must complete all requests at p99 ≤500 ms to pass the SLO |
| W4 | MetroPT B2/C512/H1024 offered 1 ms apart for TimesFM and Moirai. The in-process reference uses sequential calls |
| W5 | MetroPT context 512, 2048 and 7168 at the W2 row limit, H96, for TimesFM and Moirai. The largest context repeats the prepared timeline |
| W6 | Mixed MetroPT sizes for all three models. 16 requests every 250 ms without waiting for replies, in the fixed case order of the [continuous batching benchmark](../continuous.py) |

Tuned HTTP controls use one GPU replica. Triton 2.59 and Ray Serve 2.60
batch up to four requests with a 2 ms wait and each adapter's numerical row
limit. vTSFM schedules four requests, with whole and forecast-block modes
for TimesFM. Native FastAPI uses one upstream call at a time. Triton V2
puts the same numerical payload into a JSON BYTES tensor, so its wire
boundary includes the V2 envelope. The fixed B1/C2048/H96 TorchScript arm
runs through Triton's Python backend and applies to W1/W3 on TimesFM and Toto.
The pinned Moirai implementation fails the unmodified static export and stays
in the eager matrix. Chronos is a separate historical comparison under its
own package pins. See the [Chronos baseline](../../docs/baselines/2026-10-20/README.md).

## Reproduce on an idle GPU

Use the [Linux model setup](../../docs/model-integration.md) and the same
adapter environment for the driver and official native reference. Prepare the
[pinned AssetOpsBench fixture](../prepare_data.py) in an ignored output
directory. To build W1–W3, point to the pinned Chiller 6 JSON named in
`workloads.py`. Include `--data-dir` with the prepared MetroPT fixture to add
W6 for every model and W4/W5 for TimesFM and Moirai. A manifest built without
the fixture lists the omitted workloads and the reason.

```bash
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD"
adapter=moirai2
python=".venv-$adapter/bin/python"
"$python" -m benchmarks.engines.workloads --adapter "$adapter" \
  --chiller-file "$chiller_file" --data-dir "$metropt_fixture" \
  --out "results/engine-cases/$adapter.json"
```

Install `ray[serve]==2.60.0` into a separate directory for each adapter with
its Torch and NumPy versions constrained to the driver environment. For the
Triton server and its separate CPython 3.12 runtime, see
[the Triton setup](triton-setup.md). Set the paths below for the selected
adapter. Use repeatable, clean checkouts. Use a fresh output directory for
every run.

```bash
"$python" -m benchmarks.engines.run --adapter "$adapter" \
  --cases "results/engine-cases/$adapter.json" --output "results/engine-runs/$adapter" \
  --ray-overlay "$ray_overlay" --triton-binary "$triton_binary" \
  --triton-python "$triton_python" --rounds 3 --requests 100
```

For Moirai, add `vtsfm-moirai-univariate` to an explicit `--engines` list
to measure the existing eager FP32 univariate attention alongside
`vtsfm-whole`. Pass `--payload-form base64` with FastAPI or vTSFM engines to
compare eligible compact FP32 inputs against the default JSON lists. Each
form needs its own output directory and report. See the
[Moirai W1 study](../../docs/baselines/2026-12-03-moirai-w1/README.md).

To compare the default slots with an adapter's wider admission ceiling, run
`--engines vtsfm-whole vtsfm-whole-wide`. The wide engine runs only in FP32.
Use `--engines vtsfm-whole --precision tf32` to run the default slots and the
native reference with TF32 matmuls. The cross-engine report accepts
only FP32 runs without the wide engine, so summarize these runs separately.
Build the case manifest with `--mixed-w3` to replay mixed request shapes instead
of the W1 windows in W3.

`--trace-w3 AzureLLMInferenceTrace_conv.csv` sizes the W3 requests from
consecutive rows of the [Azure LLM inference trace 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)
(CC-BY; cite Splitwise, ISCA 2024). Download the CSV outside Git. One context
token becomes one history step (64 to 4096) and one generated token one forecast
step (1 to 1024), on real MetroPT windows, one series per request, in trace
order. `--trace-requests` (default 100) and `--trace-offset` pick the rows; run
with the same `--requests` so each round offers every row once. No public trace
of forecast requests exists: the sizes come from LLM requests, and arrival times
stay the seeded W3 schedule. Nearly every request has its own shape, so batching
by equal shape finds almost nothing to share.

`ray-wide` is a Ray Serve arm tuned for mixed traffic: 16 requests per batch at
the adapter's wider row limit, with equal shapes grouped anywhere in a batch.
The default `ray` arm batches four requests and only neighbours of the same
shape, so interleaved shapes run one call at a time. Compare `vtsfm-whole-wide`
with `ray-wide`, and `vtsfm-whole` with `ray`. Ray Serve closes a batch
`--ray-batch-wait-ms` (default 2) after its first request, even while the GPU is
busy, so a short wait keeps batches small at any cap. Sweep the wait before you
call the arm tuned.

For TimesFM and Toto, build and parity-check a fixed-shape artifact on the
same GPU first. Add `triton-compiled` to the explicit `--engines` list and
pass the resulting directory as `--export-directory`. Use the same workload
manifest for build and serving. The default uses TorchScript's optimized
executor. `--graph-executor simple` runs the serialized graph without the
optional graph optimization pass. The artifact records the choice and the
Triton backend uses it for every request.

```bash
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 VTSFM_TEST_PRECISION=fp32
"$python" -m benchmarks.engines.exports --adapter "$adapter" \
  --cases "results/engine-cases/$adapter.json" --output "results/engine-exports/$adapter"
```

The run directory contains the cases, native reference, per-request plans
and raw samples, server configuration and versions, process ownership and
cleanup records. The report requires at least three repeats of 100 qualified
requests for a complete primary cell. It preserves missing, unsupported
and failed cells. NVML residency is sampled device memory. PyTorch
allocator peaks are separate and are unavailable from some servers.

```bash
revision="$(git rev-parse HEAD)"
"$python" -m benchmarks.engines.report results/engine-runs/{timesfm25,toto2,moirai2} \
  --revision "$revision" --json results/engine-report.json --markdown results/engine-report.md
```

W6 measures short forecasts that arrive with long ones. Each burst repeats
cases `3, 0, 3, 1, 2, 1, 2, 0` twice and a final partial burst is kept, so a
100-request trace has six full bursts and four requests at 1.50 s.

| Case | Series per request (B) | History (C) | Horizon (H) |
| --- | ---: | ---: | ---: |
| 0 | 1 | 128 | 128 |
| 1 | 2 | 128 | 513 |
| 2 | 1 | 512 | 129 |
| 3 | 2 | 512 | 1024 |

Every HTTP engine replays the same cases, item IDs and offsets, and warms each
size once before timing. The independent native arm runs the same case order
one call at a time, so its W6 rows are model-call times, not queueing latency.
The report adds W6 only for source runs that schedule it. It checks the equal
offsets inside each burst and the exact case order, then reports requests/s,
series/s and scheduled-offer-to-reply p50/p95/p99 overall and for each size.
Select it with `--workloads w6`. Fixed-shape Triton exports do not apply.

For attribution, use a separate matched run with `--diagnostic` and
`--nsys PATH`, one workload and the two affected engines. Choose a single
rate for a W3 trace. Nsight attaches to the serving process and its children,
starts after readiness/parity, and writes the server trace next to that
repeat's evidence. Traced samples cannot qualify for primary timings. Keep
reports, traces and archives outside Git.

Each diagnostic point records Linux process CPU execution time across the
owned server processes and the completed requests. Treat the CPU figure
as a lower bound if the observed process set changes. To compare GPU
activity and CUDA API time for the same traffic, export both traces and
run the paired summary:

```bash
nsys export --type sqlite -o "$leader.sqlite" "$leader.nsys-rep"
nsys export --type sqlite -o "$laggard.sqlite" "$laggard.nsys-rep"
"$python" -m benchmarks.engines.profile_summary --completed 20 \
  "$leader.sqlite" "$laggard.sqlite" > results/engine-profile.json
```
