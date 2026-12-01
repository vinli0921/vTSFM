# Performance gains by optimization

This summary covers each optimization in the experiment tracker ([#101]) as of
2026-12-01, with `main` at `e3cef7c`. For each one it gives the reported
performance result and the testing workflow that produced it. Numbers are copied
from the PR body, PR comments or linked issue, or from the docs the PR changed.
The **Source** line in each section says which. Values marked *(derived)* are
arithmetic on the reported numbers; the source did not state them.

Read this before comparing numbers:

- **Unless a section says otherwise:** the hardware is the team
  A100-SXM4-40GB, with vLLM 0.33.0 V1 and Torch 2.14.0+cu130, running eager FP32
  with TF32 disabled.
- **Some runs used the Insomnia RTX A6000.** Those rows are marked **A6000** and
  are not comparable to A100 numbers.
- **Compare a result only with its own matched control.** Different PRs measured
  different revisions, workloads and harnesses.
- **"Open" PRs carry branch results** that are not on `main` yet.
- **Negative and neutral results are kept.** A regression is labeled as one, not
  dropped.
- **B, C and H** mean series per request, context length and forecast horizon.
- **The parity gate** is native vs served `rtol=atol=1e-4` unless a section
  states otherwise.

## Shared testing workflows

Many experiments reused a small set of harnesses and named workloads. The codes
below are used in the matrix and in every per-PR table.

### Performance workflows

| Code | Workflow | What it measures | Standard workload |
| --- | --- | --- | --- |
| `PERF` | `scripts/test-models.sh --profile performance` ([#29]) | A matched native single-slot HTTP server against vLLM HTTP on the same GPU, with identical pre-encoded payloads. Reports throughput (completions / wall time), p50/p95 and NVML residency. | Grid `--batches 1,4 --contexts 128,512 --horizon 96 --clients 1,4`, 5 warmups + 100 requests. Selected points (for example W1/W2 at C2048) can be run in ABBA order with `--payload`, `--forecast-precision` or `--forecast-execution`. |
| `NSYS` | Nsight host-overhead harness, `benchmarks/nsight/` ([#48]) | Per-request host vs GPU time, kernel launches and HTTP-stage spans. `http_client.py` with `launch_server.py --no-nsys` gives untraced timing. | Chiller 6 C2048/H96. Round `1` = B1, round `0b`/`0b16` = 64 or 16 rows. Also a TimesFM block-mode case. |
| `CONT` | `benchmarks/continuous.py` arrival replay | Single-slot, whole-forecast and forecast-block (continuous) serving under fixed arrivals. | Sparse (1 req/s), saturated (B2/C512/H1024 every 1 ms) and bursty (16 every 250 ms) AssetOpsBench MetroPT replays, 100 requests, queue 128. |
| `W4` | Archived **W4 burst** replay, plus its sparse/mixed companions | Continuous-batching throughput and tail latency against whole-forecast and the previous continuous build. | 100 MetroPT B2/C512/H1024 requests offered 1 ms apart, 4 slots, 16 rows, queue 128 (arrival plan from [#51]). Companions: **sparse H96** (100 Chiller 6 C2048/H96 requests 250 ms apart) and **mixed** (100 Chiller 6 H96 + 28 MetroPT H1024). Each PR drove it with its own host-local script. |
| `LOAD` | Poisson **offered-load grid with a p99 ≤ 500 ms SLO** (the [#53] grid / [#51] "W3") | The highest offered rate whose p99 stays at or below 500 ms in every repeat, plus completed req/s and worst p99 at each offer. | B1/C2048/H96 (and mixed shapes for Toto/Moirai), offered 10–160 req/s, 100 fixed-seed arrivals per point, 3 rotated repeats. |
| `XENG` | Cross-engine matrix, `benchmarks/engines/` ([#109]) | vTSFM against native, FastAPI, Ray Serve, eager Triton and fixed-shape TorchScript-on-Triton. | W1 (B1 one outstanding request), W2 (admission row limit), W3 (Poisson offers 5–160 req/s, p99 ≤ 500 ms SLO), W4 (burst), W5 (MetroPT context sweep). 3 × 100 requests per cell, every response parity-checked. |
| `CHILL` | **Chiller 6 condenser-flow fixed-shape HTTP grid** | CUDA-graph replay against eager on one fixed shape. | B5/C512/H96, all nine quantiles, 1 and 4 clients, 200 timed requests over 2 fresh servers in reversed order. |
| `HTTPAB` | Matched fresh-server **HTTP A/B** with counterbalanced run order (per-PR scripts such as `benchmarks/toto_compile.py`, `benchmarks/timesfm_graph_http.py` and `tests/test_timesfm_http_batching.py`) | Before/after throughput and latency for one change at small, fixed shapes. | Usually AssetOpsBench MetroPT at B1/C2048/H96 and B4/C512/H96 (or the [#34] B4/C128/H96 request) with 1 and 4 clients, one scheduler slot. |
| `DIRECT` | In-process / direct native microbenchmarks and probes | Model-call time, kernel launches, copy counts and transfer bytes without HTTP. | Varies per PR (for example `benchmarks/timesfm_full_graph.py`, `benchmarks/moirai_attention.py`, isolated cache-operation probes, CUDA transfer traces). |
| `FROZEN` | Frozen vLLM 0.16 vs 0.33 paired replay ([#32], [#91], [#92]) | Effect of the runtime upgrade alone. | 24 archived AssetOpsBench MetroPT HTTP workloads (C128/512 × 1/4 series × 1/4 clients, H96), 3 paired trials. |
| `RECIPE` | AssetOps conformal-anomaly **recipe wall time** | End-to-end calibration time, including model load. | Chiller 6 supply temperature, 2,048 train / 96 holdout points, coverage 0.9. |

### Correctness and memory gates

These checks are not speed measurements, but most performance PRs reported them
alongside their timing.

| Code | Workflow | What it checks |
| --- | --- | --- |
| `INTEG` | `scripts/test-models.sh --profile integration` | Native CUDA vs vLLM HTTP parity on six cases per model, including two pinned AssetOpsBench MetroPT cases. |
| `ACC` | `scripts/test-models.sh --profile accuracy` | Observed-label MAE/MASE/SQL. Manifests: the default MetroPT slice (1,120 labels), the five-signal AssetOps manifest ([#66]) or the non-overlapping windows from [#97]. |
| `MEM` | Admission suite and max-shape memory waves | Repeated four-request (or wider) maximum-shape waves, with allocator and NVML peaks and a check that memory returns to baseline. |

### PR × workflow matrix

✓ marks a workflow the PR reported results on. ◐ marks a result that comes
from the linked issue or a later comment rather than the PR body.

| PR | Category | HW | PERF | NSYS | CONT | W4 | LOAD | XENG | CHILL | HTTPAB | DIRECT | FROZEN | RECIPE | INTEG | ACC | MEM |
| --- | --- | --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| [#36] | Basic Integration | A100 | | | | | | | | | ✓ | | | ✓ | | |
| [#65] | Basic Integration | A100 | | ✓ | | | | | | | ✓ | | | ✓ | | |
| [#96] | Basic Integration | A100 | ✓ | | | | | | | | | | | ✓ | | |
| [#37] | Batching and Scheduling | A100 | | | | | | | | ✓ | | | | ✓ | | ✓ |
| [#62] | Batching and Scheduling | A100 | | ◐ | | | ◐ | | | | | | | ✓ | | ✓ |
| [#89] | Batching and Scheduling | A6000 | | | | | ✓ | | | | | | | ✓ | | |
| [#99] | Batching and Scheduling | A100 | | | | | ✓ | | | | | | | | | ✓ |
| [#102] | Batching and Scheduling | A100 | | | | | ✓ | | | | | | | | | ✓ |
| [#40] | Batching and Scheduling | A100 | | | ✓ | | | | | | | | | ✓ | | ✓ |
| [#61] | Batching and Scheduling | A100 | | | ✓ | | | | | | | | | ✓ | | ✓ |
| [#80] | Batching and Scheduling | A100 | | | | ✓ | | | | | ✓ | | | | | ✓ |
| [#81] | Batching and Scheduling | A100 | | | | ✓ | | | | | | | | | | |
| [#82] | Batching and Scheduling | A100 | | ✓ | | ✓ | | | | | ✓ | | | | | ✓ |
| [#83] | Batching and Scheduling | A100 | | ✓ | | ✓ | | | | | ✓ | | | ✓ | | ✓ |
| [#63] | Graphs, Compilation, and Precision | A100 | | | | | | | | | ✓ | | | | | |
| [#64] | Graphs, Compilation, and Precision | A100 | | | | | | | | | ✓ | | | | | |
| [#70] | Graphs, Compilation, and Precision | A100 | | | | | | | | ✓ | | | | | | ✓ |
| [#105] | Graphs, Compilation, and Precision | A100 | | | | | | | ✓ | | | | | | | |
| [#107] | Graphs, Compilation, and Precision | A100 | | | | | | | ✓ | | | | | | | |
| [#113] | Graphs, Compilation, and Precision | A100 | | | | | ✓ | | | | | | | | | |
| [#56] | Graphs, Compilation, and Precision | A100 (+A6000 probe) | ✓ | | | | | | | | ◐ | | | ✓ | | |
| [#57] | Graphs, Compilation, and Precision | A100 | ◐ | | | | | | | | | | | ✓ | ✓ | ◐ |
| [#104] | Graphs, Compilation, and Precision | A100 | | | | | | | ◐ | ✓ | ✓ | | | ✓ | ✓ | |
| [#108] | Graphs, Compilation, and Precision | A100 | | | | | | | | ✓ | | | | ✓ | ✓ | |
| [#68] | Model-specific Optimizations | A6000 | | ✓ | ✓ | | | | | | ✓ | | | ✓ | | ✓ |
| [#88] | Model-specific Optimizations | A6000 | | | | | | | | ✓ | ✓ | | | ✓ | | |
| [#94] | Model-specific Optimizations | A100 | | | | | | | | ✓ | | | | ✓ | ✓ | ✓ |
| [#93] | Model-specific Optimizations | A100 | | | | | | | | ✓ | | | | ✓ | ✓ | ✓ |
| [#95] | Model-specific Optimizations | A100 | | | | | | | | ✓ | ✓ | | | ✓ | ✓ | ✓ |
| [#46] | Model-specific Optimizations | A100 (+A6000 HTTP) | | | | | | | | ◐ | ✓ | | | ✓ | ◐ | |
| [#59] | Model-specific Optimizations | A100 | | | | | | | | | | | | | | |
| [#106] | Model-specific Optimizations | A100 | | | ✓ | | | | | | | | | | | ✓ |
| [#58] | Other | A100 | | | | | | | | | | | ✓ | | | |
| [#98] | Other | A100 | | | | | | | | | | | ✓ | | | |
| [#90] | Other | A6000 | | | | | | | | | ✓ | | | ✓ | ✓ | |
| [#66] | Other | A100 | | | | | | | | | | | | | ✓ | |
| [#97] | Other | A100 | | | | | | | | | | | | ✓ | ✓ | |
| [#91] | Other | A100 | | | | | | | | | | ✓ | | | | |
| [#92] | Other | A100 | | ✓ | | | | | | | ✓ | ✓ | | | | |
| [#48] | Other | A100 | | ✓ | ✓ | | | | | | ✓ | | | | | |
| [#109] | Other | A100 | | ✓ | | ✓ | ✓ | ✓ | | | | | | | | |

[#59] reported only an untimed GPU correctness suite.

## Headline results

These are the largest result per PR, for slides. The full context is in each
section below.

| Category | PR | Headline |
| --- | --- | --- |
| Basic Integration | [#36] | Host-to-device copies 2 → 0; device-to-host bytes 19,336 → 1,280 per forecast |
| Basic Integration | [#65] | HTTP mean latency −9.7% to −23.2% |
| Basic Integration | [#96] | Base64 inputs: single-client p50 −7.8% to −9.8%; payload ~71% smaller |
| Batching and Scheduling | [#37] | TimesFM cross-request fusion: 1.95× throughput, p95 −49.5% |
| Batching and Scheduling | [#62] | Highest passing SLO offer: Toto none → 20 req/s, Moirai 20 → 80 req/s |
| Batching and Scheduling | [#89] | A6000, 4 → 16 slots at 80 offered: 69.0 → 78.3 req/s, p99 968 → 176 ms |
| Batching and Scheduling | [#99] | Toto/Moirai 4 → 16 slots: same highest passing offers, lower p99; Moirai mixed p99 worse |
| Batching and Scheduling | [#102] | TimesFM 4 → 16 slots at 80 offered: 43.05 → 75.75 req/s, p99 1,205 → 247 ms |
| Batching and Scheduling | [#40] | **Negative:** forecast-block mode 54.6% slower than whole (5.372 → 2.441 req/s) |
| Batching and Scheduling | [#61] | Continuous 2.35/2.41 → 6.03/5.84 req/s; +14.6–15.9% over whole |
| Batching and Scheduling | [#80] | W4 +7.8%; 18 → 1 kernel launches per layer |
| Batching and Scheduling | [#81] | W4 +22.3% (8.223 → 10.061 req/s) |
| Batching and Scheduling | [#82] | W4 +4.52%, mixed +4.94%; K/V copies 320 → 8 |
| Batching and Scheduling | [#83] | W4 10.558 req/s: +1.74% vs prior continuous, +1.57% vs whole |
| Graphs, Compilation, and Precision | [#63] | **Negative:** eager paged KV 10.38% slower than dense |
| Graphs, Compilation, and Precision | [#64] | Full-forecast CUDA graphs: 5.84× (dense) / 7.00× (paged), direct |
| Graphs, Compilation, and Precision | [#70] | HTTP graphs: 2.98 → 13.92 req/s (dense), 2.71 → 14.73 req/s (paged) |
| Graphs, Compilation, and Precision | [#105] | Toto graph replay: 3.56× (1 client), 4.98× (4 clients) |
| Graphs, Compilation, and Precision | [#107] | TimesFM graph replay: 3.60× (1 client), 4.44× (4 clients) |
| Graphs, Compilation, and Precision | [#113] | W3 at 160 offered: 41.76 → 119.33 req/s, p99 1,784 → 226 ms |
| Graphs, Compilation, and Precision | [#56] | Existing compile scope: Toto −10–11% p50, TimesFM flat, **Moirai +10–15% (slower)** |
| Graphs, Compilation, and Precision | [#57] | BF16 accuracy cost +0.20% (Toto) / +0.04% (Moirai) MAE; later Toto BF16 −26% memory |
| Graphs, Compilation, and Precision | [#104] | TimesFM whole compile 1.81–2.95×; Toto stride-aware scaling +4.0–5.8% |
| Graphs, Compilation, and Precision | [#108] | TimesFM TF32 split flips: −12% memory but **+36% median latency** |
| Model-specific Optimizations | [#68] | TimesFM flip batching: B1 whole forecast 151.6 → 74.4 ms (A6000) |
| Model-specific Optimizations | [#88] | Toto fast unit scaling: B1 HTTP p50 −44% (A6000) |
| Model-specific Optimizations | [#94] | #88 + #94 on A100: +67.6% (1 client) / +71.1% (4 clients) throughput |
| Model-specific Optimizations | [#93] | Moirai wrapper reuse: 24.10 → 25.93 req/s (uncached → one entry) |
| Model-specific Optimizations | [#95] | Two-entry cache: alternating C511/C512 +6.90%, p95 −10.88% |
| Model-specific Optimizations | [#46] | Moirai fused attention: B64/C7168 p50 971 → 566 ms, peak 11.5 → 4.8 GiB |
| Model-specific Optimizations | [#59] | No performance result (correctness-only prototype, closed) |
| Model-specific Optimizations | [#106] | **Negative:** Moirai blocks 11.33 → 3.81 req/s; saves 214 MiB |
| Other | [#58] | Batched conformal calibration: 287.0 → 60.2 s (4.77×) |
| Other | [#98] | Calibration horizon cap: Toto 282.4 → 51.6 s; enables TimesFM and Moirai recipes |
| Other | [#90] | Parity fix: condenser-flow failures Toto 194 → 0, Moirai 61 → 0 |
| Other | [#66] / [#97] | Accuracy baselines, no performance claim |
| Other | [#91] / [#92] | vLLM 0.16 → 0.33: +1.1% throughput, −1.8% p95 aggregate |
| Other | [#48] | At B1 the GPU is busy only 16–27% of request time |
| Other | [#109] | Highest passing SLO offer: Moirai 80 req/s vs 20–40 for other engines; TimesFM and Toto pass only on vTSFM |

---

## Basic Integration

### [#36] Keep TimesFM forecast tensors on the model device

- **Category:** Basic Integration.
- **Status:** merged 2026-11-09 (closes #9).
- **Hardware:** A100, FP32.
- **What changed:** padding, normalization, flip invariance, quantile correction
  and formatting now stay on the GPU. Before, these steps went
  CUDA → NumPy → CUDA.
- **Workflow:** `DIRECT` (a matched CUDA trace of the worker forecast call, with
  histories 257/256/128 and H129) and `INTEG` (6/6 cases, plus 12/12 routing
  probe requests).
- **Source:** PR body.

| Workflow | Metric | Before → After | Change |
| --- | --- | --- | --- |
| `DIRECT` CUDA trace | Host-to-device copies | 2 copies (4,320 B) → 0 | eliminated |
| `DIRECT` CUDA trace | Device-to-host bytes | 19,336 → 1,280 | −93.4% *(derived)* |

No latency or throughput was reported. HTTP ingestion and serialization fall
outside the trace, and 320 four-byte scalar transfers remain.

### [#65] Vectorize HTTP request validation and context staging

- **Category:** Basic Integration.
- **Status:** merged 2026-11-17 (closes #50).
- **Hardware:** A100.
- **Workflow:** `NSYS` untraced `http_client.py` with a fresh server per point.
  - Load: C2048/H96, 10 warmups, then 100 sequential requests from one client.
  - Order: ABBA, baseline `1aeb3dd` against candidate `76b2369`.
  - Also a CPU microbenchmark (`DIRECT`) and `INTEG` (6/6 per model).
- **Source:** PR body. Issue [#48] motivated the change: `parse_request` cost
  80–87 ms at 64 rows.

| Workflow | Workload | Metric | Before → After | Change |
| --- | --- | --- | --- | --- |
| `NSYS` http_client | TimesFM 16 rows | mean latency | 221.7 → 200.1 ms | −9.7% |
| `NSYS` http_client | Toto 16 rows | mean latency | 172.4 → 146.9 ms | −14.8% |
| `NSYS` http_client | Toto 64 rows | mean latency | 386.8 → 297.1 ms | −23.2% |
| `NSYS` http_client | Moirai 16 rows | mean latency | 124.6 → 102.1 ms | −18.1% |
| `NSYS` http_client | Moirai 64 rows | mean latency | 405.1 → 316.2 ms | −21.9% |
| `DIRECT` CPU, 64×2048 | parse / context build / format | 45.9 → 5.3; 5.8 → 0.07; 3.6 → 0.9 ms | — |

The 64-row points exceed today's public row caps. JSON decode and encode are
unchanged.

### [#96] Optional base64 float32 request inputs

- **Category:** Basic Integration.
- **Status:** merged 2026-12-01 (issue [#73]).
- **Hardware:** A100, `2ecec16`.
- **Workflow:** `PERF`, one point per invocation with fresh servers in ABBA order
  (JSON runs 1 and 4, base64 runs 2 and 3), 100 requests, metric p50.
  - **W2:** C2048/H96 at 16 rows (8 for Moirai), with 1 and 4 clients.
  - **W1:** B1/C2048/H96, 1 client.
  - `INTEG` with both payload forms.
- **Source:** PR body and `docs/model-integration.md`.

| Workflow | Workload | Metric | JSON → base64 | Change |
| --- | --- | --- | --- | --- |
| `PERF` W2, 1 client | Toto 16 rows | p50 | 152.5, 150.1 → 134.3, 138.6 ms | −9.8% |
| `PERF` W2, 1 client | TimesFM 16 rows | p50 | 147.2, 145.8 → 134.0, 133.3 ms | −8.8% |
| `PERF` W2, 1 client | Moirai 8 rows | p50 | 70.8, 69.2 → 64.0, 65.1 ms | −7.8% |
| `PERF` W2, 4 clients | all models | vLLM-path p50 | — | −0.1% / −0.1% / −0.9% (inside the 2–4% repeat spread) |
| `PERF` W1 | B1 | latency | — | <1% |
| `PERF` W2 | 16-row payload | bytes | 613,913 → 175,785 | ~71% smaller |

The gain appears only when requests do not overlap. The native reference server
improved by a similar 6.3–10.0%.

## Batching and Scheduling

### [#37] Batch compatible TimesFM HTTP forecasts in the V1 worker

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-11-09.
- **Hardware:** A100.
- **Workflow:** `HTTPAB` via the opt-in GPU test `tests/test_timesfm_http_batching.py`.
  - Four AssetOpsBench points: B1/B2 × C128/C512, H96.
  - 4 clients and 4 scheduler slots in both arms, 100 timed requests per point per arm.
  - Also `INTEG` (6/6) and `MEM`.
- **Control:** executing each scheduled request separately.
- **Source:** PR body.

| Workflow | Metric | Before → After | Change |
| --- | --- | --- | --- |
| `HTTPAB` (4 points) | Throughput (geometric mean) | individual → fused | **1.95×** |
| `HTTPAB` (4 points) | p95 latency | — | **−49.5%** |
| `MEM` | Peak NVML residency | ~1.97 → 1.99 GiB | +~0.02 GiB |

Per-point numbers were not reported. Results cover compatible repeated
workloads only.

### [#62] Toto and Moirai numerical admission and bounded batching

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-11-17 (issue [#53]).
- **Hardware:** A100.
- **Workflow:** the PR itself reports only `MEM` and `INTEG`. The throughput
  results are in the "Final A100 benchmark" in issue [#53], measured at `9cde2f1`.
  - **`LOAD`:** MetroPT H96 batch-one (C2048) and mixed shapes, 100 fixed-seed
    open-loop arrivals per point, 3 rotated repeats. Arms: single slot,
    concurrent unfused, concurrent fused. 10,800 timed requests, all at parity.
  - **`NSYS`:** 12 traces, 4 closed-loop clients.
- **Source:** issue [#53] body for throughput; PR body and
  `docs/numerical-admission.md` for memory.

| Workflow | Workload | Metric | Before → After | Change |
| --- | --- | --- | --- | --- |
| `LOAD` | Toto batch-1 | Highest offer with p99 ≤ 500 ms | none (single and unfused) → 20 req/s (fused) | newly passes |
| `LOAD` | Moirai batch-1 | Highest offer with p99 ≤ 500 ms | 20 → 80 req/s | 4× |
| `LOAD` | Moirai mixed | Highest offer with p99 ≤ 500 ms | 10 → 10 req/s | none |
| `LOAD` | Toto batch-1 at 20 offered | served / p99 | unfused 8.58 req/s, 6,639.2 ms → fused 18.46 req/s, 326.3 ms | 2.15× *(derived)* |
| `LOAD` | Moirai batch-1 at 80 offered | served / p99 | unfused 26.88, 2,467.9 ms → fused 71.74, 179.6 ms | 2.67× *(derived)* |
| `NSYS` | Toto batch-1 | CUDA launches per request | 3,219.0 → 1,615.2 | −50% *(derived)* |
| `NSYS` | Moirai batch-1 | CUDA launches per request | 1,239.0 → 617.5 | −50% *(derived)* |
| `MEM` | Toto max wave | alloc / reserved / device | 2.521 / 3.020 / 4.047 GiB | — |
| `MEM` | Moirai max wave | alloc / reserved / device | 1.824 / 2.398 / 3.426 GiB | — |

Toto mixed traffic did not meet the SLO at any tested rate.

### [#89] Fuse every scheduled whole forecast within row and work limits

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-11-24 (issue [#75], part 1).
- **Hardware:** **A6000**.
- **Workflow:** `LOAD` using the [#51] W3 harness.
  - Poisson B1/C2048/H96 with `--forecast-batch-rows 16`, offered at 20/40/60/80 req/s.
  - Also a fused-call trace at 80 req/s and `INTEG` 6/6.
- **Confound:** the 8- and 16-slot arms also raised the scheduled-request and
  forward-byte limits on a local branch. Those limit changes are not part of
  this PR.
- **Source:** PR body.

| Workflow | Offered | Metric | 4 slots (main) → 8 slots → 16 slots | Change |
| --- | --- | --- | --- | --- |
| `LOAD` W3 | 20 req/s | served / p99 | 19.6, 172 ms → 19.6, 124 ms → 19.6, 120 ms | p99 −30% *(derived)* |
| `LOAD` W3 | 60 req/s | served / p99 | 58.7, 292 ms → 58.8, 156 ms → 58.8, 150 ms | p99 −49% *(derived)* |
| `LOAD` W3 | 80 req/s | served / p99 | 69.0, 968 ms → 78.2, 199 ms → 78.3, 176 ms | +13.5% served, p99 −82% *(derived)* |
| Trace | 80 req/s | requests per fused call | exactly 4 → average 5.3 (up to 8 or 16) | — |
| nvidia-smi | — | peak GPU memory | 1.5 GB → ≤1.7 GB → ≤2.1 GB | memory cost |

### [#99] Qualify wider eager FP32 fusion for Toto and Moirai

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-12-01 (issue [#86]).
- **Hardware:** A100.
- **Workflow:** `LOAD`, a replay of the [#53] grid with fresh fixed-seed Poisson
  arrivals, 100 per point, 3 repeats. Also `MEM` with 8- and 16-request maximum
  waves.
  - **Control:** 4-slot fused. **Candidate:** 16 slots.
  - 7,200/7,200 timed requests at parity.
- **Source:** PR body and `docs/numerical-admission.md`.

| Workflow | Workload | Metric | 4 → 16 slots | Change |
| --- | --- | --- | --- | --- |
| `LOAD` | Toto b1 / Toto mixed / Moirai b1 / Moirai mixed | Highest offer with p99 ≤ 500 ms | 40 / none / 80 / 10 → same | none |
| `LOAD` | Toto batch-1 at 40 | worst p99; served | 267.5 → 175.1 ms; 39.34 → 40.02 req/s | p99 −35% *(derived)* |
| `LOAD` | Moirai batch-1 at 80 | worst p99; served | 226.2 → 130.0 ms; 75.30 → 78.65 req/s | p99 −43% *(derived)* |
| `LOAD` | Moirai mixed at 30 | p99 | 672.7 → 845.7 ms | **regression** |
| `MEM` | 16-request max wave | peak device | Toto 4.040 GiB; Moirai 5.133 GiB (upstream) / 2.811 GiB (univariate) | — |

In this rerun, Toto's 4-slot control already passed at 40 req/s, against
20 req/s in the original [#53] run.

### [#102] Qualify wider TimesFM whole-forecast slots on A100

- **Category:** Batching and Scheduling.
- **Status:** open (issue [#75]); stacks on [#99].
- **Hardware:** A100.
- **Workflow:** `LOAD`.
  - One fixed B1/C2048/H96 payload on Chiller 6 supply temperature.
  - Offered 20/40/60/80 req/s, 100 arrivals, 3 repeats with server order rotated.
  - Slots 4/8/16 at `f78d688`. Also `MEM` with maximum B16/C8192/H1024 waves.
  - 3,600/3,600 requests at parity.
- **Source:** PR body, a comment, and `docs/numerical-admission.md`.

| Workflow | Metric | 4 → 8 → 16 slots | Change |
| --- | --- | --- | --- |
| `LOAD` | Highest offer with p99 ≤ 500 ms | 40 → 80 → 80 req/s | 2× (80 was the highest rate tested) |
| `LOAD` at 80 | mean served | 43.05 → 71.51 → 75.75 req/s | +76% at 16 slots *(derived)* |
| `LOAD` at 80 | worst p99 | 1,205.4 → 326.1 → 246.7 ms | −80% *(derived)* |
| `LOAD` at 60 | worst p99; served | 891.0 → 494.9 → 205.7 ms; 42.66 → 56.85 → 57.60 req/s | — |
| `MEM` | Peak NVML at max shape | 5.184 → 5.188 → 5.192 GiB | +8 MiB |

The four-window [#109] W3 run gave more variable 4-slot results than this
single-window replay, and that variability is still under investigation in [#111].

### [#40] Opt-in TimesFM forecast-block continuous batching

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-11-09.
- **Hardware:** A100.
- **Workflow:** `CONT`.
  - Arms run in order single → whole → continuous, with 4 slots and a fusion
    cap of 8. One ordered pass, 100 requests per point.
  - Also `MEM` with a 4×B4/C8192/H1024 probe.
- **Source:** PR body and `docs/baselines/2026-11-07-continuous/README.md`.

| Workflow | Scenario | Metric | Whole → Continuous | Change |
| --- | --- | --- | --- | --- |
| `CONT` | saturated | req/s | 5.372 → 2.441 | **−54.6% (negative)** |
| `CONT` | saturated | p95 | 17.785 → 39.354 s | +121.3% |
| `CONT` | sparse | req/s; p95 | 1.003 → 1.002; 0.751 → 0.812 s | p95 +8.1% |
| `CONT` | bursty | req/s; p95 | 2.820 → 2.763; 33.030 → 32.747 s | inconclusive |
| `MEM` | saturated | sampled device peak | 2.065 → 2.221 GiB | — |

The PR says explicitly that this is not a speedup. It is the baseline for
[#61] and [#80]–[#83].

### [#61] Share TimesFM decode calls across cache positions

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-11-13 (fixes #49).
- **Hardware:** A100.
- **Workflow:** `CONT`, saturated B2/C512/H1024 every 1 ms.
  - 4 slots, 8 fused series.
  - Four jobs in order baseline / candidate / candidate / baseline, with a fresh
    server each. 100 warmups and 100 timed requests; 800 timed, 0 failures.
  - Also `MEM` and native parity.
- **Source:** PR body and `docs/continuous-batching.md`.

| Workflow | Metric | Before → After | Change |
| --- | --- | --- | --- |
| `CONT` saturated | continuous req/s (two run orders) | 2.345 / 2.407 → 6.028 / 5.838 | **2.57× / 2.43×** |
| `CONT` saturated | continuous ÷ same-run whole | 0.452 / 0.465 → 1.159 / 1.146 | **+15.9% / +14.6% over whole** |

Whole-forecast serving itself varied between 5.09 and 5.20 req/s across runs.

### [#80] Fuse TimesFM decode KV appends and packing

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-11-24 (issue [#77]).
- **Hardware:** A100.
- **Workflow:** `W4`, 3 counterbalanced rotations of whole / continuous-before /
  continuous-after with fresh servers. Also two `DIRECT` probes:
  - an isolated cache operation (20 layers, kernel launches counted);
  - a fixed-cohort forecast timing.
  - 900/900 requests at parity.
- **Source:** PR body and `docs/baselines/2026-11-20-timesfm-decode-kv/README.md`.

| Workflow | Metric | Before → After | Change |
| --- | --- | --- | --- |
| `W4` | continuous req/s | 7.64 → 8.24 | **+7.8%**; closes 21.4% of the gap to whole (10.44) |
| `W4` | p95 / p99 | 12.56 → 11.65 s / 13.02 → 12.07 s | — |
| `DIRECT` isolated cache op | kernel launches per layer | 18 → 1 | — |
| `DIRECT` isolated cache op | median wall per layer | 321 → 54 µs | — |
| `DIRECT` fixed cohort | four-owner median forecast | 407.0 → 369.2 ms | −9.3% *(derived)* |
| `DIRECT` fixed cohort | one-owner median forecast | 326.5 → 332.1 ms | **regression** |
| `MEM` | peak NVML | 2,317 → 2,319 MiB | flat |

### [#81] Group compatible prefills within a bounded decode wait

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-11-21 (issue [#78]); opt-in, `VTSFM_PREFILL_GROUP_STEPS=1`.
- **Hardware:** A100.
- **Workflow:** `W4`, sparse H96 and mixed.
  - 3 rotations of whole / [#80] / grouped.
  - A sparse confirmation run in off/on/on/off order.
  - Separate traced W4 diagnostics.
  - 2,268 requests at parity.
- **Source:** PR body and `docs/baselines/2026-11-20-timesfm-prefill-grouping/README.md`.

| Workflow | Metric | Before → After | Change |
| --- | --- | --- | --- |
| `W4` | continuous req/s | 8.223 → 10.061 | **+22.3%**; closes 84.3% of the remaining gap to whole (10.403) |
| `W4` | p95 / p99 | 11.636 → 9.471 s / 12.070 → 9.845 s | — |
| `W4` trace | prefill / decode calls per 100 requests | 50 → 26 / 200 → 176 | model calls per completion 2.50 → 2.02 |
| `W4` mixed | H96 p95 / p99 | 6.955 → 6.851 s / 7.130 → 6.951 s | — |
| `W4` sparse H96 | p99 | 105.12 → 108.97 ms | +3.66% (the confirmation run showed 108.52 → 102.98 ms) |
| `MEM` | peak NVML | 2,349 → 2,359 MiB | +10 MiB |

### [#82] Bound and pack per-request prefill K/V storage

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-11-24 (issue [#76]).
- **Hardware:** A100.
- **Workflow:** `W4`, mixed and sparse.
  - Clone path `7a8b542` against packed `deda20e`, both with [#80] and [#81]
    enabled. 4 paired repeats in O/P, P/O, P/O, O/P order.
  - Also `NSYS` W4 captures, a `DIRECT` four-owner probe and `MEM`.
  - 2,624 requests at parity.
- **Source:** PR body and `docs/baselines/2026-11-20-timesfm-prefill-kv/README.md`.

| Workflow | Metric | Before → After | Change |
| --- | --- | --- | --- |
| `W4` | req/s | 9.859 → 10.304 | **+4.52%** |
| `W4` | p95 / p99 | 9.639 → 9.269 s / 10.031 → 9.637 s | — |
| `W4` mixed H96/H1024 | req/s | 16.814 → 17.644 | **+4.94%** |
| `W4` sparse H96 | req/s; p95 | 4.025 → 4.025; 100.12 → 100.81 ms | neutral |
| `NSYS` W4 | prefill `_store` host time per completion | 4.55 → 1.28 ms | — |
| `DIRECT` four-owner probe | K/V copy activities; storage time | 320 → 8; 2.49 → 0.74 ms | — |
| `MEM` | peak NVML | 2,359 → 2,389 MiB | **+30 MiB** |

### [#83] Assemble forecast quantiles once at completion

- **Category:** Batching and Scheduling.
- **Status:** merged 2026-11-22 into [#82] (issue [#79]).
- **Hardware:** A100.
- **Workflow:** `W4` in two campaigns.
  - Campaign 1: 4 paired repeats on [#82].
  - Campaign 2: all 6 orders of whole / continuous [#82] / continuous [#83].
  - Also `NSYS` W4 captures, a `DIRECT` fixed-cohort probe and `MEM`.
  - 2,600 requests at parity.
- **Source:** PR body and `docs/baselines/2026-11-20-timesfm-quantile-assembly/README.md`.

| Workflow | Metric | Before → After | Change |
| --- | --- | --- | --- |
| `W4` (6 rotations) | continuous req/s | 10.377 → **10.558** | **+1.74%** over the [#82] continuous build; **+1.57%** over whole (10.395) |
| `W4` (6 rotations) | p95 / p99 | 9.184 → 9.019 s / 9.547 → 9.378 s | — |
| `NSYS` W4 | assembly kernel launches per forecast | 160 → 26 | host time 5.14 → 1.01 ms |
| `DIRECT` fixed cohort | synchronized assembly per forecast | 2.93 → 0.54 ms | — |
| `MEM` | peak NVML | 2,365 → 2,365 MiB | flat |

This is the first continuous configuration to beat whole-forecast serving on
W4. It won 5 of 6 rotations.

## Graphs, Compilation, and Precision

### [#63] Optimized TimesFM execution with paged KV (attention ablation)

- **Category:** Graphs, Compilation, and Precision.
- **Status:** merged 2026-11-17.
- **Hardware:** A100, Triton IEEE.
- **Workflow:** `DIRECT` (`benchmarks/timesfm_native_kv.py`,
  `benchmarks/timesfm_attention_ablation.py`).
  - Cached MetroPT B2/C512/H1024.
  - 4 alternating fresh-process rounds × 100 samples per path (800 forecasts).
  - Plus a nine-shape attention micro-grid.
- **Source:** PR body and `docs/baselines/2026-11-12-native-kv/combined.md`.

| Workflow | Metric | Dense → Paged | Change |
| --- | --- | --- | --- |
| `DIRECT` B2/C512/H1024 | mean forecast | 387.455 → 427.656 ms | **10.38% slower (negative)** |
| `DIRECT` B2/C512/H1024 | pooled p95 | 406.009 → 441.234 ms | +8.68% |
| `DIRECT` attention micro, graph replay | update + attention, prefix 16 | 28.115 → 14.912 µs | 1.74–1.89× faster at short prefixes |
| `DIRECT` attention micro, graph replay | update + attention, prefix 256 | 60.575 → 79.522 µs | 31–32% slower |

The verdict was to keep the dense path for eager execution.

### [#64] Capture complete TimesFM forecasts in CUDA graphs

- **Category:** Graphs, Compilation, and Precision.
- **Status:** merged 2026-11-17.
- **Hardware:** A100.
- **Workflow:** `DIRECT` (`benchmarks/timesfm_full_graph.py`).
  - Cached MetroPT B2/C512/H1024.
  - 4 rotating fresh-process rounds × 100 calls per arm.
  - 48/48 A/B/A comparisons at parity.
- **Source:** PR body and `docs/baselines/2026-11-13-full-forecast-graphs/README.md`.

| Workflow | Metric | Eager → Graph | Change |
| --- | --- | --- | --- |
| `DIRECT` dense | mean; forecasts/s | 365.967 → 62.690 ms; 2.732 → 15.952 | **5.84×** |
| `DIRECT` paged | mean; forecasts/s | 407.767 → 58.293 ms; 2.452 → 17.155 | **7.00×** |
| `DIRECT` | paged graph vs dense graph | 62.690 → 58.293 ms | 7.01% lower |
| `DIRECT` | capture time; device peak | 0.53–0.58 s; +156–172 MiB | setup and memory cost |

### [#70] Serve fixed TimesFM forecast graphs through vLLM pooling

- **Category:** Graphs, Compilation, and Precision.
- **Status:** merged 2026-11-21.
- **Hardware:** A100.
- **Workflow:** `HTTPAB` (`benchmarks/timesfm_graph_http.py`).
  - B2/C512/H1024 MetroPT, 1 outstanding request.
  - 300 requests per mode over 3 fresh-server rounds.
  - Also `MEM` (eager fallback at B16/C8192/H1024) and 60/60 native comparisons.
- **Source:** PR body and `docs/baselines/2026-11-17-timesfm-graph-http/README.md`.

| Workflow | Metric | Eager → Graph | Change |
| --- | --- | --- | --- |
| `HTTPAB` dense | req/s; mean; p95 | 2.98 → 13.92; 335.89 → 71.64 ms; 345.32 → 72.78 ms | **4.69× lower mean latency** |
| `HTTPAB` paged | req/s; mean; p95 | 2.71 → 14.73; 368.27 → 67.70 ms; 377.21 → 68.76 ms | **5.44× lower mean latency** |
| `HTTPAB` | peak sampled device | +152 MiB (dense) / +140 MiB (paged) | memory cost |

### [#105] Add opt-in Toto CUDA Graph replay to vLLM serving

- **Category:** Graphs, Compilation, and Precision.
- **Status:** open.
- **Hardware:** A100.
- **Workflow:** `CHILL` (`benchmarks/toto_graph_http.py`), with stride-aware
  scaling from [#104]. Bit-exact on all 4,320 values.
- **Source:** PR body and an issue [#72] comment.

| Workflow | Clients | Metric | Eager → Replay | Change |
| --- | --- | --- | --- | --- |
| `CHILL` | 1 | req/s; p95 | 13.67 → 48.67; 74.84 → 21.54 ms | **3.56×** |
| `CHILL` | 4 | req/s; p95 | 15.05 → 74.88; 278.25 → 53.84 ms | **4.98×** |
| `CHILL` | — | capture; peak residency | ~0.54 s; +66 MiB | setup and memory cost |

### [#107] Serve TimesFM Chiller 6 forecasts with dense CUDA Graph replay

- **Category:** Graphs, Compilation, and Precision.
- **Status:** open.
- **Hardware:** A100.
- **Workflow:** `CHILL` (`benchmarks/timesfm_chiller_graph_http.py`), with the
  split-flip numerical body. Bit-exact on all 4,320 values.
- **Source:** PR body and an issue [#72] comment.

| Workflow | Clients | Metric | Eager → Replay | Change |
| --- | --- | --- | --- | --- |
| `CHILL` | 1 | req/s; p95 | 9.59 → 34.49; 110.35 → 30.75 ms | **3.60×** |
| `CHILL` | 4 | req/s; p95 | 10.51 → 46.66; 387.23 → 86.80 ms | **4.44×** |
| `CHILL` | — | capture; peak residency | 130–136 ms; +40 MiB | setup and memory cost |
| `CHILL` (issue [#72]) | 1 | eager → guarded whole compile req/s | 9.68 → 6.58 | **slower (negative)** |

### [#113] Serve fused TimesFM W3 requests with opt-in dense CUDA Graph replay

- **Category:** Graphs, Compilation, and Precision.
- **Status:** open (issue [#111]); stacked on [#107].
- **Hardware:** A100.
- **Workflow:** `LOAD`, a replay of the [#109] W3 Chiller 6 arrival plan at
  40/80/160 req/s offered.
  - 4 slots, 1–4 rows at C2048/H96, using one four-row graph padded by
    repeating a row.
  - 800 timed forecasts at parity.
- **Source:** PR body and issue [#111] comments.

| Workflow | Offered | Metric | Whole eager → Graph | Change |
| --- | --- | --- | --- | --- |
| `LOAD` W3 | 40 req/s | completed; p99 | 37.27 → 40.14 req/s; 302 → 67 ms | 1.08× *(derived)* |
| `LOAD` W3 | 80 req/s | completed; p99 | 41.26 → 78.55 req/s; 1,210 → 85 ms | **1.90×** *(derived)* |
| `LOAD` W3 | 160 req/s | completed; p99 | 41.76 → 119.33 req/s; 1,784 → 226 ms | **2.86×** *(derived)* |
| `LOAD` W3 | — | peak sampled residency | about +242 MiB | memory cost |

### [#56] Opt-in forecast precision and experimental compilation

- **Category:** Graphs, Compilation, and Precision.
- **Status:** merged 2026-11-17 (issue [#17]; it also landed [#57]).
- **Hardware:** A100, with an A6000 probe in comments.
- **Workflow:** `PERF`.
  - Matched eager vs compile over HTTP in both orders.
  - MetroPT B1/C512/H96, 1 client, 10 warmups + 100 requests.
  - Also `INTEG`.
- **Source:** PR body and comments, `docs/compiled-execution.md`, issue [#17].

| Workflow | Model | Metric | Eager → Compile | Change |
| --- | --- | --- | --- | --- |
| `PERF` B1/C512/H96 | Toto | p50 | 123.38, 125.06 → 110.70, 111.07 ms | −10–11% |
| `PERF` B1/C512/H96 | TimesFM | p50 | 59.23, 58.53 → 60.14, 59.76 ms | ~flat |
| `PERF` B1/C512/H96 | Moirai | p50 | 41.91, 44.16 → 48.23, 48.67 ms | **+10–15% (slower)** |
| `PERF` B1/C512/H96 | all | first request | ~0.4 s → 5.8–8.7 s | compile cost |
| `PERF` B1/C2048/H96 (issue [#17], `b3b74b0`) | TimesFM / Toto | p50 | 92.8–93.0 → 93.9–94.8; 75.4 → 93.4–94.9 ms | **no B1 gain** |

Wider compilation scope was evaluated later in [#104].

### [#57] Add native BF16 and TF32 forecast precision

- **Category:** Graphs, Compilation, and Precision.
- **Status:** merged 2026-11-13 through [#56] (issue [#21]).
- **Hardware:** A100.
- **Workflow:** `INTEG` and `ACC` on the 1,120-label MetroPT slice. The PR left
  latency and memory measurement as manual follow-up work.
  - Timing (`PERF`) and five-signal parity came later in issue [#21].
- **Source:** PR body, `docs/precision.md`, issue [#21].

| Workflow | Metric | FP32 → reduced precision | Change |
| --- | --- | --- | --- |
| `ACC` (1,120 labels) | Toto BF16 mean MAE | — | +0.1975% (accuracy cost) |
| `ACC` (1,120 labels) | Moirai BF16 mean MAE | — | +0.0429% |
| `ACC` (1,120 labels) | TF32 MAE/MASE/SQL, all models | — | <0.033% |
| `MEM` (issue [#21]) | Toto BF16 B1 sampled device | 2,414 → 1,824 MiB | −24% *(derived)* |
| `PERF` (issue [#21] final) | Toto, stride-aware, B16, C2048/H96 | BF16 / TF32 | BF16 −26% memory, −16% median; TF32 −21% median |
| `PERF` (issue [#21] final) | Moirai B8, C2048/H96 | BF16 / TF32 | BF16 −7% memory, −10% median; TF32 −16% median |
| Five-signal parity (issue [#21], `b3b74b0`) | cases passed | — | Moirai 5/5 in every mode; Toto BF16 0/5 with fast scaling and 5/5 without; TimesFM TF32 2/5 |

### [#104] A100 compilation and parity follow-up for TimesFM and Toto

- **Category:** Graphs, Compilation, and Precision. It also includes Toto
  stride-aware eager scaling, which the tracker lists under model-specific
  optimizations.
- **Status:** merged 2026-12-01 (issue [#72]).
- **Hardware:** A100.
- **Workflow:** `HTTPAB` (`benchmarks/toto_compile.py`).
  - MetroPT B1/C2048/H96 and B4/C512/H96 × 1 and 4 clients, one slot.
  - 200 requests per cell over 2 fresh-server orders.
  - Also `DIRECT` gates and ablations, five-signal `ACC`, and `INTEG`.
- **Source:** PR body; `docs/baselines/2026-11-25-timesfm-compile/`,
  `…-toto-native-layout/` and `…-toto-whole-compile/`; issue [#72] comments.

| Workflow | Arm | Metric | Before → After | Change |
| --- | --- | --- | --- | --- |
| `HTTPAB` B1/C2048, 1 client | TimesFM eager → whole compile | req/s; p95 | 10.76 → 29.37; 96.99 → 36.34 ms | **2.73×** *(derived)* |
| `HTTPAB` B1/C2048, 4 clients | TimesFM eager → whole compile | req/s | 11.60 → 34.18 | 2.95× *(derived)* |
| `HTTPAB` B4/C512, 1 / 4 clients | TimesFM eager → whole compile | req/s | 15.56 → 28.24; 17.91 → 35.93 | 1.81× / 2.01× *(derived)* |
| `HTTPAB` | TimesFM whole compile | cold specialization | 41–98 s per new shape | setup cost |
| Five-signal `ACC` | TimesFM whole compile | Chiller condenser parity misses out of 4,320 | 41 (with split flips) | **fails 1e-4** |
| `HTTPAB` 4 cells | Toto legacy → stride-aware eager scaling | req/s | 13.41 → 14.07; 14.57 → 15.42; 13.13 → 13.65; 14.54 → 15.15 | **+4.0% to +5.8%**, same peak memory, 30,186 values bit-exact |
| `HTTPAB` 4 cells | Toto eager → whole compile | req/s | 13.28 → 18.66 … 14.49 → 20.73 | +36.4% to +43.2%, but **110–145 parity misses** |
| `DIRECT` B1/C2048/H96 | Toto fixed-shape graph probe | p50 | eager 80.36 → 11.15 ms | — |
| `HTTPAB` 6-shape grid (issue [#72]) | TimesFM stats + compiled-rotary graph replay | throughput | 4.58–7.85× eager; +16.7–59.6% over dense replay | bit-exact (comment result; not in #104's diff) |
| `HTTPAB` 6-shape grid (issue [#72]) | Toto native-op compiled decoder | throughput | +4.79% to +8.68% over eager | first request ~35 s |
| `CHILL` (issue [#72]) | TimesFM dense replay → stats + compiled rotary | req/s | 35.24 → 43.11 (1 client); 46.34 → 60.67 (4 clients) | +22.3% / +30.9% |

### [#108] Enable TimesFM split flips for eager TF32

- **Category:** Graphs, Compilation, and Precision.
- **Status:** merged 2026-12-01 (issue [#21]).
- **Hardware:** A100.
- **Workflow:** `HTTPAB`.
  - Matched FP32 and TF32, 1 client, C2048/H96.
  - Two rounds of 100 requests in reversed order; the PR does not name the
    timing harness.
  - Also `INTEG` and five-signal `ACC`; 25,290 values bit-exact against native TF32.
- **Source:** PR body, `docs/precision.md`, issue [#21].

| Workflow | Metric | Packed FP32 → split TF32 | Change |
| --- | --- | --- | --- |
| `HTTPAB` B16 | peak device | 2,774 → 2,428 MiB | **−12% memory** |
| `HTTPAB` B16 | median latency | 146 → 199 ms | **+36% (slower)** |
| `HTTPAB` B1 | median latency | ~93 → 175 ms | **slower** |

This trades latency for memory. Packed TF32 failed parity before timing could
start.

## Model-specific Optimizations

### [#68] Decode TimesFM normal and flipped passes in one batched call

- **Category:** Model-specific Optimizations.
- **Status:** merged 2026-11-17 (issue [#52]).
- **Hardware:** **A6000**. The PR says these numbers are not comparable to the
  A100 baselines in [#48].
- **Workflow:** before = `bd1eca2`, after = branch, run in before / after /
  after / before order.
  - `DIRECT` in-process forecast timing with profiler kernel counts.
  - `NSYS` `http_client.py` rounds `1` and `0b16`.
  - `CONT` saturated case.
  - `MEM` admission test and `INTEG` 6/6.
- **Source:** PR body and `docs/numerical-admission.md`.

| Workflow | Workload | Metric | Before → After | Change |
| --- | --- | --- | --- | --- |
| `DIRECT` whole | B1/C2048/H96 | forecast time | 151.6 → 74.4 ms | **−50.9%**; kernels 10,790 → 5,480 |
| `DIRECT` whole | B16/C2048/H96 | forecast time | 164.2 → 120.3 ms | −26.7% |
| `DIRECT` whole | B2/C512/H1024 | forecast time | 630.9 → 307.9 ms | −51.2% |
| `DIRECT` block | B2/C512/H1024 | forecast time | 342.5 → 286.4 ms | −16.4% |
| `NSYS` round `1` | B1/C2048/H96 | HTTP mean | 101.5 → 56.4 ms | **−44.4%** |
| `NSYS` round `0b16` | 16 rows | HTTP mean | 158.9 → 132.3 ms | −16.7% |
| `CONT` saturated | whole | req/s; p95 | 8.27 → 16.47; 11,535 → 5,746 ms | +99% |
| `CONT` saturated | continuous | req/s | 10.47 → 11.89 | +13.6% |
| `MEM` | 16 series C8192/H1024 | alloc / reserved / device | 2.43 / 2.72 / 3.64 → 3.66 / 4.16 / 5.08 GiB | **~+1.2 GiB transient scratch** |

An isolated A100 before/after for this change has not been run yet.

### [#88] Bypass Toto unit-scaling autograd wrappers at inference

- **Category:** Model-specific Optimizations.
- **Status:** merged 2026-11-24 (issue #74).
- **Hardware:** **A6000**.
- **Workflow:**
  - `DIRECT` in-process forecast in ABBA order, p50 of 10 after 3 warmups.
  - `HTTPAB` servers with the flag off vs on in ABBA order; the client script
    is not named.
  - `INTEG` 6/6.
- **Source:** PR body; the quick-test table is in issue #74.

| Workflow | Workload | Metric | Before → After | Change |
| --- | --- | --- | --- | --- |
| `DIRECT` | B1/C2048/H96 | p50 | 79.5 → 42.7 ms | 1.86× |
| `HTTPAB` | B1/C2048/H96 | p50 | 88.5 → 49.2 ms and 83.9 → 47.2 ms (two jobs) | **−44%** |
| `HTTPAB` | 16 rows, one request | latency | 97.7 → 85.7 ms | −12% |
| `HTTPAB` | 4 × 16-row concurrent | latency | 351.9 → 302.6 ms | −14% |
| `DIRECT` (issue #74) | B16/C8192/H96 | p50 | 243.7 → 228.8 ms | −6% |

### [#94] Isolate Toto fast unit scaling across concurrent forecasts

- **Category:** Model-specific Optimizations.
- **Status:** merged 2026-11-22 into the [#88] branch.
- **Hardware:** A100.
- **Workflow:** `HTTPAB`.
  - The pinned [#34] AssetOpsBench request (B4/C128/H96), one slot, fresh server per arm.
  - Control then candidate, then reversed; 5 warmups + 100 requests per client count.
  - Control is `main` at `8110e34`; candidate is [#88] + [#94] combined (`c428cc2`).
  - Also `INTEG`, `ACC` (1,120 labels; native and served scores equal) and `MEM`.
- **Source:** PR body. The PR does not credit a speedup to the isolation change
  on its own.

| Workflow | Clients | Metric | Before → After | Change |
| --- | --- | --- | --- | --- |
| `HTTPAB` | 1 | req/s; p95 | 8.21 → 13.76; 123.60 → 73.99 ms | **+67.6%** |
| `HTTPAB` | 4 | req/s; p95 | 8.57 → 14.66; 488.83 → 285.28 ms | **+71.1%** |
| `HTTPAB` | — | peak NVML | 2,451 → 2,413 MiB | −38 MiB *(derived)* |

### [#93] Reuse Moirai forecast wrappers for the two most recent shapes

- **Category:** Model-specific Optimizations.
- **Status:** merged 2026-11-24. It started as a single-entry cache; [#95]
  changed it to two entries.
- **Hardware:** A100.
- **Workflow:** `HTTPAB`.
  - One MetroPT series per request, H96, one slot.
  - Fixed C512 and alternating C511 ↔ C512.
  - Also `INTEG`, `ACC` (1,120 labels) and `MEM` (73 real-checkpoint tests).
- **Source:** PR body and a 2026-11-24 comment.

| Workflow | Workload | Metric | Before → After | Change |
| --- | --- | --- | --- | --- |
| `HTTPAB` | C512, 1 client | req/s, uncached `8110e34` → single entry | 24.10 → 25.93 | +7.6% *(derived)* |
| `HTTPAB` | C512, 4 clients | req/s, uncached → single entry | 27.31 → 29.13 | +6.7% *(derived)* |
| `MEM` | all timing cells | sampled residency | 1,118.56 MiB unchanged | 0 |

The two-entry results are in [#95]. The uncached baseline and the two-entry
version were measured in separate experiments.

### [#95] Reuse two recent Moirai forecast shapes

- **Category:** Model-specific Optimizations.
- **Status:** merged 2026-11-22 into the [#93] branch.
- **Hardware:** A100.
- **Workflow:** `HTTPAB`, a three-way, six-order design across 18 accepted servers.
  - Arms: [#93] `91ddff4`, an earlier [#95] `6d2d1a5`, and the revised [#95] `6c92dcc`.
  - Also a `DIRECT` maximum-size probe, `INTEG`, `ACC` and `MEM`.
- **Source:** PR body.

| Workflow | Workload | Metric | Single → two entries | Change |
| --- | --- | --- | --- | --- |
| `HTTPAB` | C511 ↔ C512, 1 client | req/s; median; p95 | 23.17 → 24.77; 42.82 → 40.24; 46.54 → 41.48 ms | **+6.90% / −6.03% / −10.88%** |
| `HTTPAB` | C512, 1 client | req/s | 24.72 → 24.70 | −0.10% (neutral) |
| `HTTPAB` | C512, 4 clients | req/s | 28.09 → 28.23 | +0.49% |
| `DIRECT` | B8, alternating C7167/C7168, H1024 | wrappers built; peak alloc | 6 → 2; 1.823 GiB both | no memory change |

The gain from the primary lookup alone was within run-to-run variation
(paired 95% interval −1.10% to +1.47%).

### [#46] Opt-in fused attention for univariate Moirai rows

- **Category:** Model-specific Optimizations.
- **Status:** merged 2026-11-12 (issue #24); opt-in, `VTSFM_MOIRAI_ATTENTION=univariate`.
- **Hardware:** A100 for the native grid; **A6000** for the HTTP grid.
- **Workflow:**
  - `DIRECT` `benchmarks/moirai_attention.py` on synthetic univariate series,
    p50 of 10.
  - `HTTPAB` grid on the A6000, from an issue #24 comment.
  - Five-signal `ACC` (served MASE/SQL identical in both modes) and `INTEG` 6/6.
- **Source:** PR body and an issue #24 comment.

| Workflow | Workload | Metric | Upstream → Univariate | Change |
| --- | --- | --- | --- | --- |
| `DIRECT` A100 | B64/C7168/H96 | p50; peak | 971 → 566 ms; 11.5 → 4.8 GiB | **1.71×; 2.4× less memory** |
| `DIRECT` A100 | B256/C7168/H96 | peak | OOM → 18.9 GiB | **removes OOM** |
| `DIRECT` A100 | B64/C6144/H1024 | p50; peak | 12.8 → 7.4 s; 11.2 → 4.7 GiB | 1.74× |
| `DIRECT` A100 | B256/C512/H96 | p50 | 214 → 189 ms | 1.13× |
| `HTTPAB` A6000 | B1/C512/H96 | latency | 29.1 → 25.6 ms | 1.14× |
| `HTTPAB` A6000 | B8/C7168/H1024 (largest admitted shape) | latency; alloc | 2,783.9 → 1,512.6 ms; 1.83 → 0.72 GiB | **1.84×** |
| `HTTPAB` A6000 | B64/C7168/H96 | latency; alloc | 1,612.7 → 1,029.0 ms; 11.53 → 4.78 GiB | 1.57× |

The B64 and B256 points are model-call stress tests outside the public request
limits.

### [#59] Native multivariate Moirai FlexAttention experiment

- **Category:** Model-specific Optimizations.
- **Status:** closed without merge (issue [#47] closed as not planned).
- **Hardware:** A100, untimed.
- **Workflow:** an opt-in GPU correctness suite only
  (`tests/test_moirai_multivariate_attention_gpu.py`).
- **Source:** PR body and `docs/moirai-multivariate-attention.md` on the PR branch.

**No performance gain was reported.** The PR states that no latency, memory or
serving benefit was established. It passed 3/3 correctness tests at 1e-4 (max
abs diff ≤ 3.94e-6). A public multivariate request and output contract would be
needed to restart this work.

### [#106] Prototype Moirai forecast-block scheduling

- **Category:** Model-specific Optimizations.
- **Status:** open; experimental.
- **Hardware:** A100, `bbf77ea`.
- **Workflow:** `CONT` (`benchmarks.continuous --adapter moirai2`, driven by
  `qualify_replay.py`).
  - **H1024 saturation:** 2 rows × C512, offered every 1 ms.
  - **Mixed burst:** 16 requests every 250 ms.
  - 200 requests per cell over two reversed server orders.
  - Also `MEM`; 258,761 values matched exactly.
- **Source:** PR body, `docs/baselines/2026-11-25-moirai-forecast-blocks/README.md`,
  `docs/continuous-batching.md`.

| Workflow | Scenario | Metric | Whole → Stepped | Change |
| --- | --- | --- | --- | --- |
| `CONT` | H1024 saturation | req/s; p95 | 11.33 → 3.81; 8.36 → 25.30 s | **regression** |
| `CONT` | mixed burst | req/s; p95 | 8.29 → 7.86; 10.22 → 10.72 s | **regression** |
| `CONT` | both | NVML residency; Torch peak | 1,372.56 → 1,158.56 MiB; 179.79 → 85.36 MiB | **−214 MiB** |

Whole-forecast serving remains the default.

## Other

### [#58] Batch native conformal calibration forecasts

- **Category:** Other (calibration).
- **Status:** merged 2026-11-24 (issue [#18]); opt-in.
- **Hardware:** A100.
- **Workflow:** `RECIPE`, one matched pair (batched first, then native) on
  Chiller 6 supply temperature.
  - Toto 2, batch 64, seed 0.
  - Wall time includes model load.
- **Source:** PR body and comments, `docs/calibration-batching.md`.

| Workflow | Metric | Native → Batched | Change |
| --- | --- | --- | --- |
| `RECIPE` | whole-recipe wall time | 287.0 → 60.2 s | **4.77×** |
| `RECIPE` | forecast API calls | 1,844 serial → 143 batched | — |

The residuals, all 192 interval bounds and all 8 anomaly labels matched.
Reviewers noted that much of the gain may come from skipping sktime dispatch
rather than from batching itself.

### [#98] Cap conformal calibration horizon at the leads intervals read

- **Category:** Other (calibration).
- **Status:** open (issue [#19]).
- **Hardware:** A100.
- **Workflow:** `RECIPE`, capped vs uncapped on the [#58] recipe. Single runs,
  including load. The PR says this is "not a speedup claim".
- **Source:** PR body.

| Workflow | Model | Metric | Uncapped → Capped | Change |
| --- | --- | --- | --- | --- |
| `RECIPE` | Toto (`d33167a`) | wall time | 282.4 → 51.6 s | ~5.5× *(derived)*, same 8 anomaly indices |
| `RECIPE` | TimesFM | wall time | could not run → 1,512 s | enables the recipe |
| `RECIPE` | Moirai | wall time | OOM → 509 s | enables the recipe |
| `RECIPE` | all | calibration steps per origin | up to 1,024 → 97 | — |

### [#90] Use CPU-built rotary tables so FP32 Toto/Moirai match native

- **Category:** Other (parity).
- **Status:** merged 2026-11-24 (issue [#85]).
- **Hardware:** **A6000**.
- **Workflow:** `DIRECT` drift probe, `INTEG` 6/6, and five-signal `ACC` parity.
- **Source:** PR body.

**This is a correctness fix; no speed gain was reported.**

| Workflow | Metric | Before → After | Change |
| --- | --- | --- | --- |
| Five-signal `ACC` parity | condenser-flow values failing 1e-4 (of 4,320) | Toto 194 → 0; Moirai 61 → 0 | fixed |
| `DIRECT` | single-request served drift | Toto 9.2e-5, Moirai 2.1e-4 → bit-exact | — |

### [#66] Evaluate accuracy on more AssetOpsBench signals

- **Category:** Other (accuracy).
- **Status:** merged 2026-11-21.
- **Hardware:** A100.
- **Workflow:** `ACC` with `--cases data/accuracy-signals.json` (5 signals × 5
  windows, C512/H96).

**This is an accuracy baseline; no performance gain was reported.** It defines
the five-signal manifest that later PRs used for parity, accuracy and the
Chiller 6 workloads. On this run, Toto and Moirai failed parity only on
condenser flow (79 and 68 of 4,320 values); [#90] later fixed that.

### [#97] Robust AssetOps accuracy comparison

- **Category:** Other (accuracy).
- **Status:** open (issue [#84]).
- **Hardware:** A100, `8518a0e`.
- **Workflow:** `ACC` on 87 non-overlapping C512/H96 windows per model.

**This is an accuracy report; no performance gain was reported.** No model
ranks above another on any signal. On the history-mean baseline, MetroPT motor
current comes out lowest. All three models fail parity on 3 of 13 cases, all of
them condenser flow; this run predates [#90].

### [#32], [#91], [#92] Frozen vLLM 0.16 → 0.33 runtime upgrade

- **Category:** Other (runtime baseline).
- **Status:** all merged.
- **Hardware:** A100.
- **Workflow:**
  - `FROZEN`: 24 MetroPT HTTP workloads in three paired trials ([#91]) after
    the original single-pass upgrade spike ([#32]).
  - [#92] adds direct-native, native-HTTP, scheduler, encoder and `NSYS`
    attribution.
- **Source:** PR bodies; `docs/baselines/2026-11-21-frozen-runtime-pairs/`;
  `docs/baselines/2026-11-21-frozen-runtime-attribution/`; `docs/runtime-upgrade.md`.

| Workflow | Model | Metric | 0.16 → 0.33 (3-trial geomean) | Change |
| --- | --- | --- | --- | --- |
| `FROZEN` ([#91]) | all | throughput / p95 | — | **+1.1% / −1.8%** |
| `FROZEN` ([#91]) | TimesFM | throughput / p95 | — | +0.4% / −1.5% |
| `FROZEN` ([#91]) | Toto | throughput / p95 | — | +3.7% / −4.2% |
| `FROZEN` ([#91]) | Moirai | throughput / p95 | — | −0.5% / +0.3% |
| `DIRECT` native ([#92]) | Toto / Moirai | throughput | — | +3.7% / −4.5% (also present on native paths) |
| `FROZEN` ([#32] spike) | all | throughput / p95 | — | −1.7% / +1.1% (single pass) |

### [#48] Nsight breakdown of per-request host overhead

- **Category:** Other (diagnostic).
- **Status:** merged 2026-11-13.
- **Hardware:** A100.
- **Workflow:** introduces `NSYS`.
  - Native, runtime and HTTP paths on Chiller 6 C2048/H96.
  - Also a TimesFM block-mode `CONT` case.

**This is a diagnostic, with no before/after.** Its findings motivated [#65]
and [#68].

| Workflow | Metric | Value |
| --- | --- | --- |
| `NSYS` round 1 (B1) | GPU busy share of request time | 16–27% (host-bound) |
| `NSYS` round 1 | HTTP overhead over runtime | +14 / +9 / +10 ms (TimesFM / Toto / Moirai) |
| `NSYS` round 0b (B64) | in-process GPU busy | 78–98% (GPU-bound) |
| `NSYS` round 0b | `parse_request` cost | 87 / 80 ms (Toto / Moirai) |
| `CONT` block mode | whole vs continuous | 4.81 vs 2.29 req/s |

### [#109] Reproducible A100 cross-engine benchmark

- **Category:** Other (cross-engine baseline).
- **Status:** merged 2026-12-01 (closes [#51]).
- **Hardware:** A100, runtime `2e13348`.
- **Workflow:** introduces `XENG` (W1–W5, including the `LOAD`-style W3 and the
  `W4` burst).
  - 186/186 cells qualified; 55,800/55,800 requests at parity.
- **Source:** PR body, `docs/baselines/2026-11-29-cross-engine/report.md`.

| Workflow | Model | Metric | Other engines → vTSFM | Note |
| --- | --- | --- | --- | --- |
| `XENG` W3 | Moirai | highest offer with p99 ≤ 500 ms | FastAPI 20, Ray 20, Triton 40 → **80 req/s** | 2× the best other engine |
| `XENG` W3 | Toto | highest offer with p99 ≤ 500 ms | none → **20 req/s** | only passing engine |
| `XENG` W3 | TimesFM | highest offer with p99 ≤ 500 ms | none → **10 req/s** (whole and continuous) | only passing engines |
| `XENG` W4 | Moirai | throughput | best other engine (Ray) 8.55 → 11.17 req/s | — |
| `XENG` W4 | TimesFM | throughput | best other engine (Triton) 3.72 → whole 10.26 / continuous 8.43 req/s | — |
| `XENG` W1 | TimesFM | throughput | native 6.14 → whole 10.66 req/s | fixed-shape Triton reaches 10.98 req/s |
| `XENG` W1 | Toto | throughput | fixed-shape Triton 14.89 vs vTSFM 8.09 req/s | **vTSFM loses** |
| `XENG` W1 | TimesFM | peak NVML | FastAPI/Ray 3,523 vs vTSFM 5,209 MiB | **vTSFM uses more** ([#110]) |

The matrix flags 50 metric gaps of at least 10%. They are tracked in [#110],
[#111] and [#112].

[#17]: https://github.com/vinli0921/vTSFM/issues/17
[#18]: https://github.com/vinli0921/vTSFM/issues/18
[#19]: https://github.com/vinli0921/vTSFM/issues/19
[#21]: https://github.com/vinli0921/vTSFM/issues/21
[#29]: https://github.com/vinli0921/vTSFM/pull/29
[#32]: https://github.com/vinli0921/vTSFM/pull/32
[#34]: https://github.com/vinli0921/vTSFM/issues/34
[#36]: https://github.com/vinli0921/vTSFM/pull/36
[#37]: https://github.com/vinli0921/vTSFM/pull/37
[#40]: https://github.com/vinli0921/vTSFM/pull/40
[#46]: https://github.com/vinli0921/vTSFM/pull/46
[#47]: https://github.com/vinli0921/vTSFM/issues/47
[#48]: https://github.com/vinli0921/vTSFM/pull/48
[#51]: https://github.com/vinli0921/vTSFM/issues/51
[#52]: https://github.com/vinli0921/vTSFM/issues/52
[#53]: https://github.com/vinli0921/vTSFM/issues/53
[#56]: https://github.com/vinli0921/vTSFM/pull/56
[#57]: https://github.com/vinli0921/vTSFM/pull/57
[#58]: https://github.com/vinli0921/vTSFM/pull/58
[#59]: https://github.com/vinli0921/vTSFM/pull/59
[#61]: https://github.com/vinli0921/vTSFM/pull/61
[#62]: https://github.com/vinli0921/vTSFM/pull/62
[#63]: https://github.com/vinli0921/vTSFM/pull/63
[#64]: https://github.com/vinli0921/vTSFM/pull/64
[#65]: https://github.com/vinli0921/vTSFM/pull/65
[#66]: https://github.com/vinli0921/vTSFM/pull/66
[#68]: https://github.com/vinli0921/vTSFM/pull/68
[#70]: https://github.com/vinli0921/vTSFM/pull/70
[#72]: https://github.com/vinli0921/vTSFM/issues/72
[#73]: https://github.com/vinli0921/vTSFM/issues/73
[#75]: https://github.com/vinli0921/vTSFM/issues/75
[#76]: https://github.com/vinli0921/vTSFM/issues/76
[#77]: https://github.com/vinli0921/vTSFM/issues/77
[#78]: https://github.com/vinli0921/vTSFM/issues/78
[#79]: https://github.com/vinli0921/vTSFM/issues/79
[#80]: https://github.com/vinli0921/vTSFM/pull/80
[#81]: https://github.com/vinli0921/vTSFM/pull/81
[#82]: https://github.com/vinli0921/vTSFM/pull/82
[#83]: https://github.com/vinli0921/vTSFM/pull/83
[#84]: https://github.com/vinli0921/vTSFM/issues/84
[#85]: https://github.com/vinli0921/vTSFM/issues/85
[#86]: https://github.com/vinli0921/vTSFM/issues/86
[#88]: https://github.com/vinli0921/vTSFM/pull/88
[#89]: https://github.com/vinli0921/vTSFM/pull/89
[#90]: https://github.com/vinli0921/vTSFM/pull/90
[#91]: https://github.com/vinli0921/vTSFM/pull/91
[#92]: https://github.com/vinli0921/vTSFM/pull/92
[#93]: https://github.com/vinli0921/vTSFM/pull/93
[#94]: https://github.com/vinli0921/vTSFM/pull/94
[#95]: https://github.com/vinli0921/vTSFM/pull/95
[#96]: https://github.com/vinli0921/vTSFM/pull/96
[#97]: https://github.com/vinli0921/vTSFM/pull/97
[#98]: https://github.com/vinli0921/vTSFM/pull/98
[#99]: https://github.com/vinli0921/vTSFM/pull/99
[#101]: https://github.com/vinli0921/vTSFM/issues/101
[#102]: https://github.com/vinli0921/vTSFM/pull/102
[#104]: https://github.com/vinli0921/vTSFM/pull/104
[#105]: https://github.com/vinli0921/vTSFM/pull/105
[#106]: https://github.com/vinli0921/vTSFM/pull/106
[#107]: https://github.com/vinli0921/vTSFM/pull/107
[#108]: https://github.com/vinli0921/vTSFM/pull/108
[#109]: https://github.com/vinli0921/vTSFM/pull/109
[#110]: https://github.com/vinli0921/vTSFM/issues/110
[#111]: https://github.com/vinli0921/vTSFM/issues/111
[#112]: https://github.com/vinli0921/vTSFM/issues/112
[#113]: https://github.com/vinli0921/vTSFM/pull/113
