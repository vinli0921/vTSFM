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

| Hypothesis | Optimization | Predicted effect | Measured effect (A100) |
| --- | --- | --- | --- |
| Host cost is per model call, not per series, so fusing ready requests into one call shares that cost; batch-64 profiling showed spare GPU capacity | vLLM scheduling with cross-request fusion (4 slots) | Close to 4x throughput at saturation with 4 slots, smaller when arrivals are sparse or shapes mismatch | 3.72x (TimesFM), 3.59x (Toto), 2.95x (Moirai) vs 1 slot at 80 req/s |
| Replaying a captured graph replaces about 11,000 launches with one, so latency should fall toward GPU-busy time | Full-forecast CUDA graph replay (TimesFM B2/C512/H1024) | Several times lower latency at a fixed shape, for a small amount of extra graph memory | 4.71x (dense, 345 to 73 ms), 5.46x (paged, 377 to 69 ms) |
| cProfile showed most of Toto's 72 ms batch-1 wall time in unit-scaling autograd wrappers, with only 9.7 ms of kernels | Toto fast unit scaling | Batch-1 latency down by at least about 30 ms, about 1.7x | 1.63x to 1.70x (1.72x to 1.78x with the stride-aware default) |
| For univariate rows the variate bias is constant per head, so the dense attention path and its quadratic bias tensor can be dropped for fused SDPA | Moirai fused univariate SDPA | Large peak-memory cut at long context, modest latency gain | 1.25x median (0.96x to 1.74x), up to 7.2 GiB less peak memory, avoids OOM at B256/C7168 |
| Conformal calibration runs many growing-origin forecasts one at a time with the GPU mostly idle, so batching them amortizes the per-call cost | Batched Toto anomaly calibration | Several times lower wall time, with some extra memory | 282.3 s to 57.8 s (4.89x), identical anomalies |
| Yielding at decode-block boundaries lets short and late requests join without waiting for long ones | TimesFM continuous block batching | Wins on bursty or mixed-horizon traffic; about break-even or worse when saturated with same-shape requests | 1.80x on bursty load, 0.83x on saturated load vs whole-forecast |
| Inductor fuses elementwise kernels, which should reduce the launch count | `torch.compile` | Modest gain, about 10% | 0.85x to 0.99x at B1/C512 (slower) |

---

## 4. Results Summary

All rows are A100, FP32 unless noted, from W&B round 2 of December 14, 2026
(commit `5710108`, runs tagged `round-2-dec14`).

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Throughput, TimesFM, one client at B1 (W1) | FastAPI: 5.79 req/s | vTSFM whole: 10.19 req/s | 1.8x | [W&B report][wandb-report] |
| Throughput, TimesFM, 80 offered req/s (W3) | FastAPI: 5.88 req/s | vTSFM whole: 40.71 req/s | 6.9x | [W&B report][wandb-report] |
| Throughput, Toto, B1 / 80 req/s | FastAPI: 8.04 / 8.20 req/s | vTSFM whole: 13.45 / 53.08 req/s | 1.7x / 6.5x | [W&B report][wandb-report] |
| Throughput, Moirai, B1 / 80 req/s | FastAPI: 24.42 / 24.37 req/s | vTSFM whole: 22.55 / 76.30 req/s | 0.92x / 3.1x | [W&B report][wandb-report] |
| Highest rate meeting p99 ≤ 500 ms SLO | FastAPI: none (TimesFM, Toto), 20 req/s (Moirai) | vTSFM: 40 (TimesFM), 40 (Toto), 80 req/s (Moirai) | | [W&B report][wandb-report] |
| Latency, TimesFM fixed-shape forecast | eager | CUDA graph replay | 4.71x (dense) / 5.46x (paged) | [W&B report][wandb-report] |
| Toto anomaly calibration time | 282.3 s | 57.8 s | 4.89x | [W&B report][wandb-report] |
| Peak GPU memory, Toto anomaly calibration | serial | batched | +434 MiB | [W&B report][wandb-report] |
| Peak GPU memory, Moirai long context | upstream attention | univariate SDPA | up to 7.2 GiB less (18.0 to 10.8 GiB at B256/C4096) | [W&B report][wandb-report] |
| Forecast quality | native upstream forecast | vTSFM forecast | matches at `atol=rtol=1e-4`: 22,200 of 22,200 timed round 2 requests (see Section 8) | [W&B report][wandb-report] |

[wandb-report]: <https://forge.coreweave.com/wandb/jc6980-columbia-university/vtsfm-a100-final/reports/vTSFM-on-A100,-round-2-(14-Dec-2026,-PR-120-@-5710108)--VmlldzoxODQ0MTExNw==>

**Measurement method:** one backend resident on an idle GPU at a time; warmed
FP32 inference with TF32 off; base64 request payloads for the cross-engine comparison (JSON for the
per-optimization groups such as fusion); three rounds of 100 requests per point; seeded
Poisson arrivals for offered-load runs; startup, warm-ups and numerical checks
are excluded from timed samples. Throughput is completed requests over wall time; reported throughput is the median over the three rounds.

**Headline result:** on one A100-40GB, vTSFM's cross-request fusion serves TimesFM
at 40.7 req/s at 80 req/s offered load, 6.9x a FastAPI server running the upstream
model (5.9 req/s), and every response matches the native model within 1e-4.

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

The headline TimesFM throughput comparison comes from the cross-engine driver
(about 20 minutes on one A100):

```bash
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD"
chiller_file=/path/to/AssetOpsBench/src/couchdb/scenarios_data/shared/iot/chiller_6.json
.venv-timesfm25/bin/python -m benchmarks.engines.workloads --adapter timesfm25 \
  --chiller-file "$chiller_file" --data-dir data --out results/engine-cases/timesfm25.json
.venv-timesfm25/bin/python -m benchmarks.engines.run --adapter timesfm25 \
  --cases results/engine-cases/timesfm25.json --output results/engine-runs/timesfm25 \
  --engines fastapi vtsfm-whole --workloads w1 w3 --rates 10 20 40 80 \
  --payload-form base64 --rounds 3 --requests 100
```

**Checkpoints:** not needed; pinned Hugging Face checkpoints download on first use.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/jc6980-columbia-university/vtsfm-a100-final
- **Platform:** Weights & Biases
- **Run tags:** runs are grouped by optimization (11 groups); baseline and optimized arms are tagged per group.
  The 640 runs of the final round are tagged `round-2-dec14` (December 14, commit `5710108`);
  the earlier December 2 round is kept and tagged `round-1-dec02`.
- **Report:** [vTSFM on A100, round 2 (December 14, 2026)][wandb-report]

---

## 8. Correctness, Trade-offs and Observations

**Correctness check:** every completed nine-quantile forecast is compared with an
independent native FP32 forecast from the pinned upstream model at
`atol=rtol=1e-4`. In round 2 all 22,200 timed requests of the FastAPI, native and
vTSFM comparison passed. The November 29 cross-engine matrix, which also covers Ray
Serve and Triton, passed 55,800 of 55,800 timed requests
([report](docs/baselines/2026-11-29-cross-engine/report.md)).
Batched anomaly calibration flagged the same 8 anomalies with bit-identical residuals.

**Observations:**

- **Fusion (3.72x TimesFM, 3.59x Toto, 2.95x Moirai, 4 slots vs 1 at 80 req/s):** it
  works because host overhead is per call; at batch 1 the GPU was 16 to 27% busy,
  and batching shifts work onto the idle GPU. Gains shrink to 5 to 8% on
  mixed-size traffic, where fewer requests share a shape.
- **CUDA graph replay (4.71x dense, 5.46x paged):** it removes the roughly 11,000
  per-forecast launches that Nsight identified. Paged KV went from slower than
  dense in eager mode to faster under graphs, which shows host dispatch had been
  hiding its kernel efficiency.
- **Toto fast unit scaling (1.63x to 1.70x; 1.72x to 1.78x stride-aware):** it removes Python autograd wrapper
  overhead that cProfile identified as the main cost; outputs match the upstream path within 1e-4.
- **Trade-offs:** batched calibration uses 434 MiB more peak memory. CUDA graphs
  only apply to the captured shape and hold private graph memory. Fused Moirai
  attention cuts memory but must stay opt-in. Reduced precision is not free:
  TimesFM TF32 failed parity.
- **What did not work:** `torch.compile` was 0.85x to 0.99x at B1/C512, because
  compiling only the inner modules leaves outer dispatch eager and adds guard
  transitions. Continuous block batching was 0.83x (TimesFM), 0.33x (Moirai) and
  0.26x (Toto) on saturated load, since unshared per-block steps add overhead when
  whole forecasts already batch fully. Packed flip decoding gave 1.97x in the
  December 2 round but had 69 of 4,320 parity misses, so it is not safe by default;
  the split-linear variant measured in round 2 gave 1.79x (107.8 to 60.2 ms) with no
  misses. Moirai was 0.92x vs FastAPI at B1, because it is already the
  cheapest model with the least overhead to remove at batch 1.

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
