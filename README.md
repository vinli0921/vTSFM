# HPML Final Project: vTSFM, a vLLM-Style Serving Engine for Time-Series Foundation Models

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui
> **Mentor:** Dhaval Patel (IBM)

---

## Team Information

- **Team ID:** 15
- **Team Name:** vTSFM
- **Members:**
  - Vincent Li (vl2631, GitHub: [@vinli0921](https://github.com/vinli0921)): vLLM V1 plugin architecture and transport/routing, numerical admission control and request lifecycle, cross-request batching and forecast-block continuous batching, TimesFM/Toto CUDA Graph serving and paged KV, Moirai serving hotpath, CI/Modal GPU testing, and cross-engine A100 benchmarking
  - Tony Chen (tc3416, GitHub: [@TonyChen06](https://github.com/TonyChen06)): project conception, GPU compute and workspace management, initial TimesFM/Toto/Moirai adapters, reduced precision (TF32/BF16) and `torch.compile`, TimesFM shared continuous decode, batched conformal calibration, and 16-slot fusion qualification
  - Taylor Le Lievre (tjl2152, GitHub: [@tlelievre26](https://github.com/tlelievre26)): Toto2 and Moirai integration, preprocessing and conformal anomaly detection optimizations, model benchmarking and testing code, project management during team meetings
  - Jiahao Chen Zhou (jc6980, GitHub: [@zcjhao](https://github.com/zcjhao)): profiling, model-specific optimizations and benchmarking

### Contribution Statements

*Each member writes their own statement (2 to 4 sentences).*

- **Vincent Li:** Built the core vTSFM vLLM V1 plugin architecture, including the general adapter registry, numerical request transport, versioned output routing, request lifecycle and cancellation handling, numerical admission policies across TimesFM, Toto, and Moirai, and the CPU and Modal GPU CI suites. Implemented whole-forecast cross-request batching, the V1 synchronous forecast-block continuous batching scheduler and worker, and Moirai serving hotpath optimizations alongside TimesFM paged native-KV and fixed-shape CUDA Graph serving (4.71x dense and 5.46x paged replay speedups) and Toto CUDA Graph serving. Built and ran the cross-engine A100 benchmark harness comparing vTSFM against FastAPI, Ray Serve, and Triton, and led runtime parity and qualification across the serving optimizations.
- **Tony Chen:** Conceived the vTSFM project and provisioned and managed the shared GPU compute and workspace environment throughout the project. Built the initial vLLM pooling adapters for TimesFM 2.5, Toto 2, and Moirai 2.0, and implemented opt-in reduced precision (TF32/BF16, including split-flip TimesFM TF32) and guarded `torch.compile` execution across all three model families. Implemented shared autoregressive decode across KV-cache positions for TimesFM continuous batching (~2.5x saturated speedup), batched conformal calibration for the AssetOpsBench Toto anomaly recipe (4.89x speedup with identical anomalies), and A100 qualification of wider 16-slot eager FP32 fusion profiles across Toto, Moirai, and TimesFM.
- **Taylor Le Lievre:** I integrated the Toto and Moirai adaptors to our shared execution contract, which enabled requests to run as a single batched GPU call without the adaptor adding an additional round trip through the CPU, and enabled mixed-length batches for Moirai. I also optimized the preprocessing of incoming HTTP requests to use vectorized validation and allow base64 inputs to reduce payload size, and optimized a conformal-anomaly detection workflow (used by AssetOpsBench) to cut out a large volume of redundant forecasting steps. Finally, I expanded the suite of AssetOpsBench signals we evaluate on to include 5 new signals across the Chiller 6 and MetroPT set, and reworked the accuracy comparison, parity tests, and MASE/SQL scaling in our test workflow to be more robust to outliers and more informative during failures. I also took on the role of coordinating objectives and an agenda for team meetings, and lead project management discussions around which issues and goals we should prioritize.
- **Jiahao Chen Zhou:** I built the baseline profiling harness and led the measurement and bottleneck steps, including the Nsight Systems breakdown of per-request host overhead (`benchmarks/nsight/`) on the A6000 and A100. From those findings I implemented model-specific optimizations: batching TimesFM's normal and sign-flipped decodes in one call, bypassing Toto's unit-scaling autograd wrappers at inference, and fused univariate attention for Moirai (`src/vtsfm/adapters/`). I also worked on scheduler-level fusion of whole forecasts and on numerical parity with the native models. Finally, I ran the A100 re-measurement round and built the W&B dashboard and report that the results table comes from.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/vinli0921/vTSFM |
| Experiment-tracking dashboard | [W&B project `vtsfm-a100-final`](https://forge.coreweave.com/wandb/jc6980-columbia-university/vtsfm-a100-final) |
| Final report | [`deliverables/Team15_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team15_HPML_Final_Presentation.pptx`](deliverables/) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

We optimize **inference** serving of three pretrained time-series foundation
models (TimesFM 2.5, Toto 2 and Moirai 2.0 small) behind a vLLM-based HTTP server
on one A100. Industrial monitoring sends bursts of small forecast requests, and
the stock way to serve these models runs one request per model call. At batch
size 1 the GPU is busy for only 16 to 27% of each request, because Python
dispatch and thousands of kernel launches dominate. Our target is that
host-side overhead.

---

## 2. Model and Setup

- **Models:** TimesFM 2.5 200M (`google/timesfm-2.5-200m-pytorch`), Toto 2 313M
  (`Datadog/Toto-2.0-313m`), Moirai 2.0 small (`Salesforce/moirai-2.0-R-small`).
  Chronos-2 (`amazon/chronos-2`) is kept as the historical baseline.
- **Framework:** vLLM 0.33.0 (V1 runner), PyTorch 2.14.0 (CUDA 13.0), Transformers 5.20.2.
  The Chronos-2 baseline uses vLLM 0.16.0 and PyTorch 2.9.1 (CUDA 12.8).
- **Dataset:** [IBM AssetOpsBench](https://github.com/IBM/AssetOpsBench) sensor data
  (Apache-2.0): Chiller 6 supply temperature and the MetroPT-3 compressor fixture
  ([UCI, CC BY 4.0](https://doi.org/10.24432/C5VW3R)). See
  [third-party notices](THIRD_PARTY_NOTICES.md).
- **Changes from the upstream implementation:** model-specific adapters under
  `src/vtsfm/adapters/` that keep each model's pinned upstream forecast semantics
  (normalization, quantile heads, masks) while running them as vLLM plugins.
  Optional paths include fixed-shape CUDA graphs (TimesFM, Toto), fused univariate
  SDPA attention (Moirai), Toto fast unit scaling, and TimesFM forecast-block
  continuous batching.
- **Hardware:** 1x NVIDIA A100-SXM4-40GB (GCP, driver 595.91.07) for the final
  results; 1x NVIDIA RTX A6000 (Columbia Insomnia cluster) for earlier profiling.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** each model's native upstream forecast served by a single-worker
  FastAPI server behind the same HTTP request format, FP32, one upstream call at a time.
- **Bottleneck:** host-side compute. Nsight Systems shows the GPU busy for only
  16 to 27% of a batch-1 request. The rest is Python and PyTorch dispatch plus
  about 11,000 (TimesFM), 3,200 (Toto) and 1,200 (Moirai) small kernel launches
  per forecast. Serving is therefore host-bound: each model call pays a fixed
  CPU cost, which caps throughput near 1/latency while the GPU idles. At batch 64
  over HTTP, request parsing adds about 80 to 87 ms per request.
  ([Nsight report](docs/baselines/2026-11-10-nsight-host-overhead/README.md))

Measured effects come from the [December 17 W&B report][wandb-dec17] unless a row names another source.
"Native" is the FastAPI baseline.

| Hypothesis | Optimization | Predicted effect | Measured effect (A100) |
| --- | --- | --- | --- |
| Host cost is per model call, not per series, so fusing ready requests into one call shares that cost; batch-64 profiling showed spare GPU capacity | vLLM scheduling with cross-request fusion (4 slots) | Close to 4x throughput at saturation with 4 slots, smaller when arrivals are sparse or shapes mismatch | 3.19x (TimesFM), 3.67x (Toto), 2.96x (Moirai) vs 1 slot at 80 req/s; only 1.05x to 1.07x on mixed-horizon bursts |
| Replaying a captured graph replaces thousands of launches (about 11,000 for TimesFM) with one, so latency should fall toward GPU-busy time | Whole-forecast CUDA graph replay on top of fusion (C2048/H96, 1 to 4 rows) | Several times lower latency at a fixed shape, for a small amount of extra graph memory | One-client p95 vs fusion alone: 111 to 46 ms (TimesFM), 79 to 22 ms (Toto), 44 to 15 ms (Moirai). Throughput at 320 req/s: 2.82x, 2.91x, 1.86x. Costs 52 to 348 MiB more peak memory |
| cProfile showed most of Toto's 72 ms batch-1 wall time in unit-scaling autograd wrappers, with only 9.7 ms of kernels | Toto fast unit scaling | Batch-1 latency down by at least about 30 ms, about 1.7x | 1.72x to 1.78x with the stride-aware default ([December 14][wandb-report]) |
| For univariate rows the variate bias is constant per head, so the dense attention path and its quadratic bias tensor can be dropped for fused SDPA | Moirai univariate attention | Large peak-memory cut at long context, modest latency gain | Dropping the bias saved the most memory but failed parity on one signal. The current default keeps a compact bias and passes: 1.16x at B4/C2048, and 1.27x with 2.6 GiB less peak memory at B64/C7168 ([study](docs/moirai-attention.md)) |
| Conformal calibration runs many growing-origin forecasts one at a time with the GPU mostly idle, so batching them amortizes the per-call cost | Batched Toto anomaly calibration | Several times lower wall time, with some extra memory | 282.3 s to 57.8 s (4.89x), identical anomalies ([December 14][wandb-report]) |
| Yielding at decode-block boundaries lets short and late requests join without waiting for long ones | Continuous block batching | Wins on bursty or mixed-horizon traffic; about break-even or worse when saturated with same-shape requests | vs whole-forecast fusion: 1.44x (TimesFM), 0.94x (Toto), 0.91x (Moirai) on mixed bursts; 0.91x, 0.26x, 0.33x on saturated 1,024-step load |
| Inductor fuses elementwise kernels, which should reduce the launch count | `torch.compile` | Modest gain, about 10% | 1.09x (TimesFM), 0.95x (Toto), 0.74x (Moirai) vs each model's eager default at B1/C512 |

---

## 4. Results Summary

All rows are A100, FP32 unless noted. The main comparison is the W&B report of
December 17, 2026: Chiller 6 supply temperature, one series per request, 2,048
history points, 96 forecast steps and nine quantiles. "Fusion" is vTSFM with four
slots and cross-request fusion; "replay" adds whole-forecast CUDA graphs.

| Metric | Baseline (native FastAPI) | vTSFM fusion | vTSFM fusion + replay | Replay vs. baseline | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Throughput at 320 offered req/s, TimesFM | 5.58 req/s | 33.04 req/s | 93.32 req/s | 16.7x | [Dec 17][wandb-dec17] |
| Throughput at 320 offered req/s, Toto | 7.99 req/s | 53.92 req/s | 156.76 req/s | 19.6x | [Dec 17][wandb-dec17] |
| Throughput at 320 offered req/s, Moirai | 23.74 req/s | 99.47 req/s | 184.84 req/s | 7.8x | [Dec 17][wandb-dec17] |
| Throughput at 80 offered req/s, TimesFM | 5.60 req/s | 33.46 req/s | 77.11 req/s | 13.8x | [Dec 17][wandb-dec17] |
| Throughput at 80 offered req/s, Toto | 8.04 req/s | 54.32 req/s | 79.51 req/s | 9.9x | [Dec 17][wandb-dec17] |
| Throughput at 80 offered req/s, Moirai | 23.79 req/s | 77.46 req/s | 80.18 req/s | 3.4x | [Dec 17][wandb-dec17] |
| One-client p95 latency, TimesFM | 184.36 ms | 111.04 ms | 46.32 ms | 74.9% lower | [Dec 17][wandb-dec17] |
| One-client p95 latency, Toto | 128.35 ms | 79.27 ms | 21.63 ms | 83.1% lower | [Dec 17][wandb-dec17] |
| One-client p95 latency, Moirai | 44.49 ms | 44.01 ms | 15.40 ms | 65.4% lower | [Dec 17][wandb-dec17] |
| Highest tested rate with p99 ≤ 500 ms, TimesFM / Toto / Moirai | none / none / 20 req/s | 20 / 40 / 160 req/s | 160 / 320 / 320 req/s | | [Dec 17][wandb-dec17] |

At 80 req/s the replay servers nearly keep up with arrivals, so those rows are
capped by the offered load rather than by the server.

| Other results | Baseline | Optimized | Change | Source |
| --- | --- | --- | --- | --- |
| Peak GPU memory at 80 req/s, TimesFM / Toto / Moirai | fusion | fusion + replay | +52 / +282 / +348 MiB | [Dec 17][wandb-dec17] |
| TimesFM BF16, B4/C2048/H96 | FP32: 9.43 req/s | BF16: 8.98 req/s | 0.95x, 460 MiB less peak memory | [Dec 17][wandb-dec17] |
| Peak GPU memory, Moirai B64/C7168/H96 | upstream attention: 11.53 GiB | univariate attention: 8.94 GiB | 2.6 GiB less | [attention study](docs/moirai-attention.md) |
| Toto anomaly calibration time | serial: 282.3 s | batched: 57.8 s | 4.89x, +434 MiB peak memory | [Dec 14][wandb-report] |
| Forecast quality | native upstream forecast | vTSFM forecast | 18,900 of 18,900 timed requests match at `atol=rtol=1e-4` | [Dec 17][wandb-dec17] |

[wandb-dec17]: <https://forge.coreweave.com/wandb/jc6980-columbia-university/vtsfm-a100-final/reports/vTSFM-serving-results-on-A100-for-December-17--VmlldzoxODQ1NDIwMA>
[wandb-report]: <https://forge.coreweave.com/wandb/jc6980-columbia-university/vtsfm-a100-final/reports/vTSFM-on-A100,-round-2-(14-Dec-2026,-PR-120-@-5710108)--VmlldzoxODQ0MTExNw==>

**Measurement method (December 17 main comparison):** one server at a time on one
A100; FP32 with TF32 off; JSON payloads; the same inputs and arrival schedules for
all three configurations; three rounds of 100 timed requests per point with server
order rotated. One-client runs wait for each reply; offered-load runs use seeded
Poisson arrivals at 10 to 320 req/s, with latency measured from the scheduled
arrival. Throughput is total completions over total wall time, including queue
drain, and percentiles pool the 300 requests. The p99 target must hold in all three
rounds. Startup, graph capture (0.8 to 1.4 s), warm-ups and numerical checks are not
timed. TimesFM and Moirai ran on build `a73bbf1f` and Toto on `ade1152c`.

**Headline result:** on one A100-40GB under a burst of 320 req/s, vTSFM with fusion
and CUDA graph replay completes 7.8x to 19.6x as many requests per second as native
FastAPI (Toto: 156.8 vs 8.0 req/s). With one client, p95 latency is 65 to 83% lower.
Every timed response matches the native model within 1e-4. These are 100-request
bursts, so they show overload handling, not a sustained arrival rate. Replay covers
the captured C2048/H96 shape; other shapes run eagerly.

---

## 5. Repository Structure

```
.
├── README.md
├── LICENSE, NOTICE, THIRD_PARTY_NOTICES.md
├── pyproject.toml          # pinned dependencies per adapter (extras)
├── src/vtsfm/              # serving engine: vLLM plugin, batching, scheduling
│   └── adapters/           # chronos2/, timesfm25/, toto2/, moirai2/
├── scripts/                # setup.sh, doctor.sh, serve.sh, request.sh, smoke.sh, test-models.sh
├── benchmarks/             # benchmark drivers, engines/ (cross-engine), nsight/ (profiling)
├── examples/               # example /pooling requests per model
├── tests/                  # CPU and GPU tests
├── docs/                   # usage guide, design notes, baselines/ (dated measurement reports)
└── ci/                     # CI helpers
```

---

## 6. How to Reproduce

The [usage guide](docs/usage.md) has the full serving and benchmarking details.

### 6.1 Environment

```bash
git clone https://github.com/vinli0921/vTSFM.git
cd vTSFM
./scripts/setup.sh --cpu                  # CPU-only: tests and dry runs
./scripts/doctor.sh --cpu
./scripts/setup.sh --adapter timesfm25    # GPU env; also toto2, moirai2
```

Dependency versions for the reported results are pinned in `pyproject.toml` (one extra per adapter) and installed by `setup.sh`.

**Requirements:** Linux, Python 3.11 or 3.12, an NVIDIA GPU with a CUDA 13
driver (the reference is an A100 40 GB). On Insomnia, follow
[docs/insomnia.md](docs/insomnia.md).

### 6.2 Data

```bash
.venv/bin/python -m benchmarks.prepare_data --output data
```

The data is not committed. The script downloads the pinned AssetOpsBench
MetroPT fixture into `data/` and records checksums and imputed rows.

### 6.3 Baseline and Optimized Runs

```bash
./scripts/serve.sh --adapter timesfm25 --backend vtsfm --port 8001
curl --fail-with-body -H 'Content-Type: application/json' \
  --data-binary @examples/timesfm25.json http://127.0.0.1:8001/pooling
```

The native-vs-vTSFM performance profile:

```bash
./scripts/test-models.sh --adapter timesfm25 --profile performance --contexts 512 --batches 1 --clients 1,4
```

The cross-engine comparison (FastAPI, Ray Serve, Triton, vTSFM) is documented in
[benchmarks/engines/README.md](benchmarks/engines/README.md).

### 6.4 Evaluation

```bash
./scripts/test-models.sh --adapter timesfm25 --profile integration   # served vs native parity
./scripts/test-models.sh --adapter timesfm25 --profile accuracy      # forecast scoring
```

### 6.5 Profiling

```bash
benchmarks/nsight/run.sh results/nsight-NEW timesfm25 toto2 moirai2
```

See [benchmarks/nsight/README.md](benchmarks/nsight/README.md) for the required
`NSYS`, `AOB_ROOT` and `HF_HOME` variables. Open the reports in Nsight Systems.

### 6.6 Quickstart: Headline Result

The Toto part of the headline (native FastAPI, fusion, and fusion with CUDA graph
replay, from one client up to 320 req/s) comes from one driver and needs one idle A100:

```bash
./scripts/setup.sh --adapter toto2
export PYTHONPATH=src:tests:.
chiller_file=/path/to/AssetOpsBench/src/couchdb/scenarios_data/shared/iot/chiller_6.json
.venv-toto2/bin/python -m benchmarks.engines.workloads --adapter toto2 \
  --chiller-file "$chiller_file" --out results/toto-cases.json
.venv-toto2/bin/python -m benchmarks.toto_replay_http --gpu 0 \
  --cases results/toto-cases.json --output results/toto-replay
```

Add `--smoke` for a short functional check. See the
[usage guide](docs/usage.md#reproduce-the-toto-replay-comparison) for the benchmark
settings. For FastAPI against fusion on TimesFM or Moirai, use the
[cross-engine driver](benchmarks/engines/README.md).

**Checkpoints:** not needed; pinned Hugging Face checkpoints download on first use.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/jc6980-columbia-university/vtsfm-a100-final
- **Platform:** Weights & Biases
- **Final results:** [vTSFM serving results on A100 for December 17][wandb-dec17]. The report links the
  trial tables and the scheduling and precision runs behind Sections 3 and 4.
- **Earlier rounds:** [December 14 report][wandb-report] (640 runs tagged `round-2-dec14`, commit `5710108`)
  and the December 2 runs (tagged `round-1-dec02`).

---

## 8. Correctness, Trade-offs and Observations

**Correctness check:** every completed nine-quantile forecast is compared with an
independent native FP32 forecast from the pinned upstream model at
`atol=rtol=1e-4`. In the December 17 comparison all 18,900 timed requests
(16,329,600 values) passed. The November 29 cross-engine matrix, which also covers Ray
Serve and Triton, passed 55,800 of 55,800 timed requests
([report](docs/baselines/2026-11-29-cross-engine/report.md)).
Batched anomaly calibration flagged the same 8 anomalies with bit-identical residuals.

**Observations:**

- **Fusion (3.19x TimesFM, 3.67x Toto, 2.96x Moirai, 4 slots vs 1 at 80 req/s):** it
  works because host overhead is per call; at batch 1 the GPU was 16 to 27% busy,
  and batching shifts work onto the idle GPU. Gains shrink to 5 to 7% on
  mixed-horizon bursts, where fewer requests share a shape.
- **CUDA graph replay (1.86x to 2.91x over fusion at 320 req/s):** it replaces the
  many small per-forecast launches that Nsight identified with one. It also helps
  a single client, which fusion cannot batch: p95 falls 58 to 73% compared with fusion alone.
- **Partial batches matter:** at 80 req/s, 260 of 300 Toto requests ran in groups
  smaller than four. Capturing one graph per batch size from one to four rows cut p99 from
  133 to 59 ms compared with a single four-row graph.
- **Toto fast unit scaling (1.72x to 1.78x, December 14):** it removes Python autograd wrapper
  overhead that cProfile identified as the main cost; outputs match the upstream path within 1e-4.
- **Trade-offs:** CUDA graphs only apply to the captured shapes and add 52 to 348 MiB
  of peak memory. Batched calibration uses 434 MiB more. TimesFM BF16 saves 460 MiB
  but is 5% slower than FP32.
- **What did not work:** `torch.compile` was 0.95x (Toto) and 0.74x (Moirai) at B1/C512
  and only 1.09x on TimesFM; compiling only the inner modules leaves outer dispatch
  eager and adds guard transitions. Continuous block batching was 0.91x (TimesFM),
  0.33x (Moirai) and 0.26x (Toto) on saturated load, since unshared per-block steps
  add overhead when whole forecasts already batch fully. Fusion alone barely helps
  Moirai with one client (1.06x vs FastAPI), because it is already the cheapest model.
- **Parity failures we fixed:** packed TimesFM flip decoding, TimesFM TF32 and fused
  Moirai attention were fast but first missed the tolerance on some inputs. The current versions keep
  the native projection sizes and attention layout, and pass. The fixed flip
  decoding still gave 1.79x (107.8 to 60.2 ms, December 14).

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude Code, Codex | Information sourcing, debugging and polishing; Claude Code also wrote first drafts of the README analysis text, which team members reviewed and approved | Implementation code, benchmark scripts, docs and this README | Structure and design were human-generated; implementation was AI-assisted and reviewed by humans |
| Antigravity | Porting the slide template to our presentation slides | Presentation slides | Structure and design were human-generated; slide formatting was AI-assisted and visually reviewed by humans |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the Apache-2.0 License. See [`LICENSE`](LICENSE). Upstream software
and datasets keep their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md).

```bibtex
@misc{team15_2026hpml,
  title  = {vTSFM: A vLLM-Style Serving Engine for Time-Series Foundation Models},
  author = {Li, Vincent and Chen, Tony and Le Lievre, Taylor and Chen Zhou, Jiahao},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/vinli0921/vTSFM}
}
```

**Contact:** open a GitHub Issue or email jc6980@columbia.edu.
