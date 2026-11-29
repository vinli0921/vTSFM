# A100 cross-engine serving benchmark

The final matrix qualified **186/186 cells and 55,800/55,800 timed requests**.
Each cell has three 100-request repeats. All completed nine-quantile forecasts
matched independent native FP32 at `atol=rtol=1e-4`. The largest absolute
difference was 0.0003815 and satisfied the combined absolute and relative
tolerance. The qualification report found zero integrity errors. The GPU
ownership records showed no foreign GPU processes during the accepted runs
and an empty set after each run.

| Model | Qualified cells | Highest W3 offer under the 500 ms p99 SLO | Main result |
| --- | ---: | --- | --- |
| Moirai 2 | 60 | vTSFM 80, eager Triton 40, FastAPI and Ray Serve 20 req/s | vTSFM served 11.17 req/s in the W4 burst, followed by Ray 8.55, Triton 7.82 and FastAPI 3.33 |
| TimesFM 2.5 | 79 | Both vTSFM modes 10 req/s | Whole-forecast led the stock continuous path in the W4 burst, 10.26 vs. 8.43 req/s. The fixed-shape Triton arm used 2,509 MiB peak at W1 |
| Toto 2 | 47 | vTSFM 20 req/s | Fixed-shape Triton served W1 at 14.89 req/s and 69.8 ms p95. vTSFM served W3 at nominal 20 req/s with 366.6 ms p99 |

The SLO requires all requests to finish at p99 ≤500 ms in every repeat.
A blank entry in the detailed tables means no tested rate passed this gate
for that engine. W3 rates describe offered requests. Throughput measures
completed requests over the full drain.

## Reproduction and scope

Use the [benchmark driver](../../../benchmarks/engines/README.md) and
[Triton setup](../../../benchmarks/engines/triton-setup.md). The clean
benchmark revision was
[`e52b5553`](https://github.com/vinli0921/vTSFM/commit/e52b55531dbdd8624d6e211a5bc8ab12b707d2cc),
with runtime and model code from main
[`2e13348b`](https://github.com/vinli0921/vTSFM/commit/2e13348b61a9ffe4c12ac29e5963c4bc69533668).
All runs used one NVIDIA A100-SXM4-40GB, driver 595.91.07, PyTorch
2.14.0+cu130, and FP32 with CUDA matmul TF32 disabled. vTSFM used vLLM
V1 0.33.0. The controls used Ray Serve 2.60.0 and Triton 2.59.0.
Server startup measurements cover fresh server processes with pinned
checkpoints already cached locally.

W1–W3 use four windows of AssetOpsBench Chiller 6 supply temperature. W4
and W5 use the prepared MetroPT histories for TimesFM and Moirai. W2
and W5 use the common admitted limits of B16 for TimesFM and Toto and B8
for Moirai. W5 at C7168 repeats the prepared timeline. Direct native W3
records a single FIFO worker with the same offered arrival plans as HTTP.
W4's direct native result uses sequential model calls. [The historical
Chronos baseline](../2026-10-20/README.md) has its own pins and workload.

The fixed TorchScript arm uses the pinned tensor forecast as a serialized
graph and the simple TorchScript executor in Triton's Python backend.
TimesFM and Toto passed save/reload and HTTP parity at B1/C2048/H96.
That geometry covers W1 and W3, with one row per numerical call. Moirai
uses eager Triton. Its pinned upstream implementation failed TorchScript
export in Lightning and einops shape handling. The fixed path changes both
the forecast wrapper and graph execution, so the comparison measures
that combined path. The initial optimized TimesFM GPU executor did not
return its reload parity result within six minutes.

## Measured gaps and follow-ups

The detailed tables flag 50 metric comparisons at or above 10%. The
paired traces use 20 requests per arm in separate diagnostic runs. They
are useful for isolating work in the serving path. The primary
three-repeat, 100-request cells supply the throughput and latency results.

- **TimesFM GPU residency, 43 flags across W1–W5.** Full-matrix W1
  residency was 5,209 MiB for whole-forecast vTSFM, 3,523 MiB for
  FastAPI/Ray, 4,013 MiB for eager Triton, and 2,509 MiB for fixed-shape
  Triton. vTSFM's PyTorch reserve was 4,158 MiB versus 2,484 MiB for
  FastAPI/Ray, while W1 peak allocations were within about 10 MiB.
  When the diagnostic runs warmed only W1, vTSFM used 2,073 MiB of NVML
  residency and 994 MiB of reserve. FastAPI and Ray held 2,047 MiB and
  980 MiB, and both Triton arms held more than vTSFM. The gap tracks
  memory retained after the larger preflight shapes run. The evidence
  identifies the reserve as the main source for the arms exposing Torch
  counters. [#110](https://github.com/vinli0921/vTSFM/issues/110)
- **TimesFM W3 at 40 offered requests/s, two tail flags.** Eager Triton
  pooled p95/p99 were 2.143/2.232 s versus 2.523/2.778 s for whole-forecast
  vTSFM. Whole-forecast served 23.18 req/s pooled versus Triton's 21.56
  and won p99 in the first repeat. Its three p99 results were 0.272,
  2.789, and 2.577 s. Client dispatch p95 stayed below 2 ms, placing
  the tail after submission. The short trace captured a faster vTSFM
  regime with 48,901 CUDA launches versus Triton's 98,253. The source
  of the slow serving regime remains open. [#111](https://github.com/vinli0921/vTSFM/issues/111)
- **Toto W1 fixed-shape execution, three flags.** Fixed Triton led
  p95 in all three repeats and served 14.89 req/s at 69.8 ms pooled
  p95 versus vTSFM at 8.09 req/s and 159.7 ms. Eager Triton on the
  same endpoint served 6.20 req/s at 304.8 ms p95. The two dominant
  GEMMs had essentially equal times in the paired traces and the fixed
  path had slightly more total GPU-active time in the short capture.
  The graph and forecast-wrapper contributions need separate controls
  inside vTSFM. The fixed arm's single-row execution missed
  the W3 SLO at 20 offered requests/s. [#72](https://github.com/vinli0921/vTSFM/issues/72)
  · [PR #105](https://github.com/vinli0921/vTSFM/pull/105)
- **Toto W2 sequential tail, two flags.** Eager Triton pooled
  p95/p99 were 200.6/212.7 ms versus 227.7/246.5 ms for vTSFM. vTSFM
  had higher throughput at 5.61 versus 5.27 req/s and won the tail in
  one repeat. The traced dominant GEMM matched at 1,679 calls and about
  1,007 ms in both arms. The vTSFM trace spent more elapsed time in
  CUDA synchronization calls. Those spans include blocked wait, and the
  benchmark leaves the exact delaying stage open. [#112](https://github.com/vinli0921/vTSFM/issues/112)
  · [#73](https://github.com/vinli0921/vTSFM/issues/73)

Moirai produced no external HTTP wins at or above the 10% threshold.
TimesFM W4 also has an internal difference. Whole-forecast won all three
bursts at 10.26 vs. 8.43 req/s pooled and 9.30 vs. 11.45 seconds p95.
This benchmark uses the stock continuous scheduler with prefill grouping
disabled. The earlier matching optimization experiment enabled one-step
grouping. Its ablation measured 50→26 prefill calls and 200→176 decode
calls under the same 100-request burst. The 20-request trace here had
similar GPU-active time for both paths. [#78](https://github.com/vinli0921/vTSFM/issues/78)
· [#79](https://github.com/vinli0921/vTSFM/issues/79)

## Nsight pairs

GPU active measures the union of kernel, copy, and memset intervals over
the Nsight capture. The capture includes the small per-point warmup.
CPU ms per request sums Linux execution counters across stable owned
server processes during the timed span. It can exceed request wall time
when threads or processes run concurrently.

| Model and workload | Comparison in printed order | GPU active | Server CPU ms per request |
| --- | --- | ---: | ---: |
| TimesFM W1 | FastAPI / vTSFM whole | 6.91% / 7.08% | 655.5 / 360.5 |
| TimesFM W1 | Ray Serve / vTSFM whole | 6.31% / 6.97% | 895.5 / 370.0 |
| TimesFM W1 | Eager Triton / vTSFM whole | 6.70% / 6.59% | 656.0 / 396.0 |
| TimesFM W1 | Fixed Triton / vTSFM whole | 17.01% / 14.55% | 134.5 / 175.5 |
| TimesFM W3 at 40 | Eager Triton / vTSFM whole | 13.60% / 16.81% | 102.5 / 55.5 |
| TimesFM W4 | vTSFM whole / vTSFM continuous | 10.67% / 14.33% | 228.0 / 236.0 |
| Toto W1 | Fixed Triton / vTSFM whole | 16.65% / 13.44% | 114.0 / 124.5 |
| Toto W2 | Eager Triton / vTSFM whole | 21.88% / 20.62% | 240.0 / 258.5 |

## Raw evidence

The run reports, traces, and checksummed archives are in
`hpml:~/vtsfm-issue51-current/report-finished.btBZWH`.

| Archive | SHA-256 |
| --- | --- |
| `raw-evidence.tar.gz` | `b2499c57d5ef036fef8dba09418809309b249264c8e65509a59d1e1af8b85aaf` |
| `profiles-evidence.tar.gz` | `d8307f3c7b796cb28cc44c35af8666589bb5b361ec8fa5bc924b30eba4beb2df` |

The timing archive includes immutable case manifests, native reference
predictions, request plans, per-request timings and parity, runtime
package pins, launch metadata, and cleanup records. The profile archive
contains the Nsight reports and matching diagnostic requests. Export an
Nsight report to SQLite with `nsys export --type sqlite` to regenerate
the GPU summaries.

## W1

| Model | Case / offer | Engine | Status | Done/offered | p50 / p95 / p99 ms | req/s (range) | series/s | Warm / peak NVML MiB | Peak allocated / reserved MiB | 500 ms SLO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moirai2 | W1 | fastapi | complete | 300/300 | 41.51 / 45.01 / 49.76 | 24.00 (23.68–24.40) | 24.00 | 3020.56 / 3020.56 | 84.82 / 1980.00 | — |
| moirai2 | W1 | native | complete | 300/300 | 36.27 / 42.64 / 46.94 | 27.06 (26.45–27.42) | 27.06 | 2996.56 / 2996.56 | 76.70 / 1964.00 | — |
| moirai2 | W1 | ray | complete | 300/300 | 52.64 / 56.16 / 61.50 | 18.84 (18.75–18.95) | 18.84 | 3020.56 / 3020.56 | 84.82 / 1980.00 | — |
| moirai2 | W1 | triton | complete | 300/300 | 45.18 / 50.02 / 55.74 | 21.77 (21.46–22.06) | 21.77 | 3483.38 / 3483.38 | — / — | — |
| moirai2 | W1 | vtsfm-whole | complete | 300/300 | 43.21 / 45.66 / 47.79 | 23.06 (22.92–23.21) | 23.06 | 3018.56 / 3018.56 | 76.95 / 1966.00 | — |
| timesfm25 | W1 | fastapi | complete | 300/300 | 170.39 / 178.36 / 195.88 | 5.83 (5.79–5.86) | 5.83 | 3522.56 / 3522.56 | 923.69 / 2484.00 | — |
| timesfm25 | W1 | native | complete | 300/300 | 161.61 / 169.10 / 190.64 | 6.14 (6.14–6.14) | 6.14 | 3526.56 / 3526.56 | 914.94 / 2496.00 | — |
| timesfm25 | W1 | ray | complete | 300/300 | 187.07 / 408.51 / 418.69 | 4.34 (3.25–5.34) | 4.34 | 3522.56 / 3522.56 | 923.69 / 2484.00 | — |
| timesfm25 | W1 | triton | complete | 300/300 | 174.82 / 297.68 / 308.74 | 5.15 (4.32–5.71) | 5.15 | 4013.38 / 4013.38 | — / — | — |
| timesfm25 | W1 | triton-compiled (optional) | complete | 300/300 | 70.02 / 138.13 / 142.50 | 10.98 (7.63–14.49) | 10.98 | 2509.38 / 2509.38 | — / — | — |
| timesfm25 | W1 | vtsfm-continuous | complete | 300/300 | 95.79 / 193.18 / 204.86 | 8.57 (6.60–10.30) | 8.57 | 5210.56 / 5210.56 | 933.35 / 4158.00 | — |
| timesfm25 | W1 | vtsfm-whole | complete | 300/300 | 92.82 / 98.83 / 112.76 | 10.66 (10.60–10.74) | 10.66 | 5208.56 / 5208.56 | 933.36 / 4158.00 | — |
| toto2 | W1 | fastapi | complete | 300/300 | 121.74 / 252.48 / 267.06 | 7.10 (5.65–8.20) | 7.10 | 2556.56 / 2556.56 | 1343.04 / 1518.00 | — |
| toto2 | W1 | native | complete | 300/300 | 120.14 / 272.22 / 275.57 | 6.24 (4.16–8.34) | 6.24 | 2526.56 / 2526.56 | 1334.92 / 1496.00 | — |
| toto2 | W1 | ray | complete | 300/300 | 140.78 / 297.79 / 304.01 | 5.60 (3.94–7.09) | 5.60 | 2556.56 / 2556.56 | 1343.04 / 1518.00 | — |
| toto2 | W1 | triton | complete | 300/300 | 135.95 / 304.84 / 311.30 | 6.20 (4.86–7.32) | 6.20 | 3013.38 / 3013.38 | — / — | — |
| toto2 | W1 | triton-compiled (optional) | complete | 300/300 | 66.60 / 69.81 / 75.63 | 14.89 (14.63–15.21) | 14.89 | 2869.38 / 2869.38 | — / — | — |
| toto2 | W1 | vtsfm-whole | complete | 300/300 | 140.70 / 159.68 / 177.32 | 8.09 (6.43–13.20) | 8.09 | 2512.56 / 2512.56 | 1312.63 / 1460.00 | — |

## W2

| Model | Case / offer | Engine | Status | Done/offered | p50 / p95 / p99 ms | req/s (range) | series/s | Warm / peak NVML MiB | Peak allocated / reserved MiB | 500 ms SLO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moirai2 | W2 | fastapi | complete | 300/300 | 76.48 / 83.58 / 94.17 | 12.93 (12.79–13.06) | 103.41 | 3020.56 / 3020.56 | 261.21 / 1980.00 | — |
| moirai2 | W2 | native | complete | 300/300 | 51.79 / 54.22 / 55.60 | 19.15 (18.98–19.32) | 153.19 | 2996.56 / 2996.56 | 253.09 / 1964.00 | — |
| moirai2 | W2 | ray | complete | 300/300 | 82.71 / 88.72 / 93.80 | 12.01 (12.01–12.01) | 96.06 | 3020.56 / 3020.56 | 261.21 / 1980.00 | — |
| moirai2 | W2 | triton | complete | 300/300 | 84.02 / 90.78 / 94.65 | 11.76 (11.70–11.79) | 94.06 | 3483.38 / 3483.38 | — / — | — |
| moirai2 | W2 | vtsfm-whole | complete | 300/300 | 67.02 / 71.39 / 78.99 | 14.81 (14.60–15.03) | 118.52 | 3018.56 / 3018.56 | 253.39 / 1966.00 | — |
| timesfm25 | W2 | fastapi | complete | 300/300 | 282.95 / 486.49 / 500.08 | 2.96 (2.53–4.16) | 47.30 | 3522.56 / 3522.56 | 1280.64 / 2484.00 | — |
| timesfm25 | W2 | native | complete | 300/300 | 172.58 / 185.19 / 211.68 | 5.73 (5.64–5.78) | 91.63 | 3526.56 / 3526.56 | 1272.89 / 2496.00 | — |
| timesfm25 | W2 | ray | complete | 300/300 | 226.47 / 465.90 / 503.58 | 3.89 (3.23–4.35) | 62.29 | 3522.56 / 3522.56 | 1280.64 / 2484.00 | — |
| timesfm25 | W2 | triton | complete | 300/300 | 232.47 / 470.07 / 483.81 | 3.50 (2.82–4.30) | 56.01 | 4013.38 / 4013.38 | — / — | — |
| timesfm25 | W2 | vtsfm-continuous | complete | 300/300 | 148.69 / 229.67 / 251.57 | 6.29 (5.60–6.76) | 100.63 | 5210.56 / 5210.56 | 1562.17 / 4158.00 | — |
| timesfm25 | W2 | vtsfm-whole | complete | 300/300 | 146.14 / 151.14 / 167.54 | 6.80 (6.79–6.81) | 108.87 | 5208.56 / 5208.56 | 1562.28 / 4158.00 | — |
| toto2 | W2 | fastapi | complete | 300/300 | 166.49 / 362.81 / 367.58 | 4.13 (3.29–5.67) | 66.03 | 2556.56 / 2556.56 | 1413.94 / 1518.00 | — |
| toto2 | W2 | native | complete | 300/300 | 123.63 / 274.95 / 292.10 | 5.92 (3.87–8.11) | 94.77 | 2526.56 / 2526.56 | 1405.82 / 1496.00 | — |
| toto2 | W2 | ray | complete | 300/300 | 172.82 / 356.28 / 371.04 | 5.23 (4.37–5.84) | 83.62 | 2556.56 / 2556.56 | 1413.94 / 1518.00 | — |
| toto2 | W2 | triton | complete | 300/300 | 187.88 / 200.65 / 212.67 | 5.27 (5.24–5.29) | 84.30 | 3013.38 / 3013.38 | — / — | — |
| toto2 | W2 | vtsfm-whole | complete | 300/300 | 204.74 / 227.71 / 246.49 | 5.61 (4.69–8.32) | 89.83 | 2512.56 / 2512.56 | 1376.22 / 1460.00 | — |

## W3

| Model | Case / offer | Engine | Status | Done/offered | p50 / p95 / p99 ms | req/s (range) | series/s | Warm / peak NVML MiB | Peak allocated / reserved MiB | 500 ms SLO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moirai2 | 5 req/s | fastapi | complete | 300/300 | 44.01 / 79.39 / 100.42 | 5.08 (4.94–5.21) | 5.08 | 3020.56 / 3036.56 | 102.10 / 1980.00 | pass |
| moirai2 | 5 req/s | native | complete | 300/300 | 38.44 / 64.28 / 84.45 | 5.08 (4.94–5.21) | 5.08 | 2996.56 / 2996.56 | 76.70 / 1964.00 | — |
| moirai2 | 5 req/s | ray | complete | 300/300 | 55.25 / 92.39 / 121.51 | 5.08 (4.94–5.21) | 5.08 | 3020.56 / 3022.56 | 109.83 / 1982.00 | pass |
| moirai2 | 5 req/s | triton | complete | 300/300 | 47.71 / 76.77 / 88.55 | 5.08 (4.94–5.21) | 5.08 | 3483.38 / 3485.38 | — / — | pass |
| moirai2 | 5 req/s | vtsfm-whole | complete | 300/300 | 46.15 / 71.88 / 83.16 | 5.08 (4.94–5.21) | 5.08 | 3018.56 / 3020.56 | 101.99 / 1968.00 | pass |
| moirai2 | 10 req/s | fastapi | complete | 300/300 | 44.94 / 113.76 / 134.42 | 10.13 (9.84–10.37) | 10.13 | 3036.56 / 3044.56 | 110.06 / 1980.00 | pass |
| moirai2 | 10 req/s | native | complete | 300/300 | 38.45 / 87.50 / 108.60 | 10.14 (9.85–10.38) | 10.14 | 2996.56 / 2996.56 | 76.70 / 1964.00 | — |
| moirai2 | 10 req/s | ray | complete | 300/300 | 59.11 / 132.37 / 177.69 | 10.12 (9.83–10.36) | 10.12 | 3022.56 / 3022.56 | 109.83 / 1982.00 | pass |
| moirai2 | 10 req/s | triton | complete | 300/300 | 47.29 / 82.97 / 87.73 | 10.13 (9.84–10.37) | 10.13 | 3485.38 / 3485.38 | — / — | pass |
| moirai2 | 10 req/s | vtsfm-whole | complete | 300/300 | 46.07 / 76.19 / 93.23 | 10.13 (9.85–10.38) | 10.13 | 3020.56 / 3020.56 | 128.01 / 1968.00 | pass |
| moirai2 | 20 req/s | fastapi | complete | 300/300 | 94.65 / 210.72 / 276.91 | 20.12 (19.51–20.58) | 20.12 | 3044.56 / 3076.56 | 143.20 / 1980.00 | pass |
| moirai2 | 20 req/s | native | complete | 300/300 | 66.07 / 163.38 / 206.19 | 20.15 (19.56–20.61) | 20.15 | 2996.56 / 2996.56 | 76.70 / 1964.00 | — |
| moirai2 | 20 req/s | ray | complete | 300/300 | 155.66 / 275.10 / 310.33 | 19.76 (19.09–20.50) | 19.76 | 3022.56 / 3022.56 | 109.83 / 1982.00 | pass |
| moirai2 | 20 req/s | triton | complete | 300/300 | 57.37 / 89.46 / 100.67 | 20.09 (19.47–20.55) | 20.09 | 3485.38 / 3487.38 | — / — | pass |
| moirai2 | 20 req/s | vtsfm-whole | complete | 300/300 | 52.16 / 81.86 / 89.55 | 20.11 (19.49–20.58) | 20.11 | 3020.56 / 3022.56 | 151.99 / 1970.00 | pass |
| moirai2 | 40 req/s | fastapi | complete | 300/300 | 914.40 / 1618.71 / 1709.83 | 24.35 (24.10–24.65) | 24.35 | 3076.56 / 3336.56 | 402.15 / 1980.00 | fail |
| moirai2 | 40 req/s | native | complete | 300/300 | 629.67 / 1192.50 / 1274.44 | 27.27 (26.95–27.62) | 27.27 | 2996.56 / 2996.56 | 76.70 / 1964.00 | — |
| moirai2 | 40 req/s | ray | complete | 300/300 | 1181.77 / 1796.26 / 1945.60 | 23.31 (22.59–23.88) | 23.31 | 3022.56 / 3022.56 | 135.64 / 1982.00 | fail |
| moirai2 | 40 req/s | triton | complete | 300/300 | 70.00 / 98.83 / 115.05 | 39.81 (38.72–41.02) | 39.81 | 3487.38 / 3487.38 | — / — | pass |
| moirai2 | 40 req/s | vtsfm-whole | complete | 300/300 | 66.61 / 91.44 / 101.11 | 39.55 (38.44–40.26) | 39.55 | 3022.56 / 3022.56 | 151.99 / 1970.00 | pass |
| moirai2 | 80 req/s | fastapi | complete | 300/300 | 1535.20 / 2755.28 / 2879.13 | 24.35 (24.04–24.56) | 24.35 | 3336.56 / 3336.56 | 402.15 / 1980.00 | fail |
| moirai2 | 80 req/s | native | complete | 300/300 | 1252.86 / 2348.08 / 2500.67 | 27.19 (26.44–27.73) | 27.19 | 2996.56 / 2996.56 | 76.70 / 1964.00 | — |
| moirai2 | 80 req/s | ray | complete | 300/300 | 1576.11 / 2467.29 / 2637.00 | 26.09 (25.36–27.35) | 26.09 | 3022.56 / 3024.56 | 159.81 / 1984.00 | fail |
| moirai2 | 80 req/s | triton | complete | 300/300 | 155.65 / 275.69 / 681.40 | 62.65 (53.27–70.26) | 62.65 | 3487.38 / 3487.38 | — / — | fail |
| moirai2 | 80 req/s | vtsfm-whole | complete | 300/300 | 91.11 / 132.70 / 144.27 | 76.47 (74.61–77.48) | 76.47 | 3022.56 / 3022.56 | 151.99 / 1970.00 | pass |
| moirai2 | 160 req/s | fastapi | complete | 300/300 | 1851.09 / 3317.94 / 3449.98 | 24.51 (24.18–24.87) | 24.51 | 3336.56 / 3336.56 | 402.15 / 1980.00 | fail |
| moirai2 | 160 req/s | native | complete | 300/300 | 1556.62 / 2918.43 / 3056.18 | 27.26 (27.05–27.66) | 27.26 | 2996.56 / 2996.56 | 76.70 / 1964.00 | — |
| moirai2 | 160 req/s | ray | complete | 300/300 | 1510.39 / 2419.54 / 2701.28 | 31.84 (29.11–34.02) | 31.84 | 3024.56 / 3024.56 | 159.81 / 1984.00 | fail |
| moirai2 | 160 req/s | triton | complete | 300/300 | 434.57 / 769.89 / 814.19 | 71.04 (70.24–72.69) | 71.04 | 3487.38 / 3487.38 | — / — | fail |
| moirai2 | 160 req/s | vtsfm-whole | complete | 300/300 | 289.80 / 484.74 / 512.83 | 91.51 (89.20–93.98) | 91.51 | 3022.56 / 3022.56 | 151.99 / 1970.00 | fail |
| timesfm25 | 5 req/s | fastapi | complete | 300/300 | 744.37 / 5183.14 / 5951.80 | 4.58 (4.28–5.03) | 4.58 | 3522.56 / 3716.56 | 1118.69 / 2484.00 | fail |
| timesfm25 | 5 req/s | native | complete | 300/300 | 368.62 / 822.64 / 1005.58 | 5.02 (4.87–5.15) | 5.02 | 3526.56 / 3526.56 | 914.94 / 2496.00 | — |
| timesfm25 | 5 req/s | ray | complete | 300/300 | 790.69 / 7288.90 / 7987.37 | 3.95 (3.53–5.09) | 3.95 | 3522.56 / 3534.56 | 947.49 / 2496.00 | fail |
| timesfm25 | 5 req/s | triton | complete | 300/300 | 323.08 / 742.60 / 1098.77 | 4.95 (4.69–5.14) | 4.95 | 4013.38 / 4041.38 | — / — | fail |
| timesfm25 | 5.0 req/s | triton-compiled (optional) | complete | 300/300 | 144.30 / 714.74 / 962.30 | 5.05 (4.91–5.18) | 5.05 | 2509.38 / 2509.38 | — / — | fail |
| timesfm25 | 5 req/s | vtsfm-continuous | complete | 300/300 | 118.79 / 338.96 / 372.30 | 5.03 (4.87–5.13) | 5.03 | 5210.56 / 5210.56 | 1116.67 / 4158.00 | pass |
| timesfm25 | 5 req/s | vtsfm-whole | complete | 300/300 | 125.63 / 356.49 / 371.97 | 5.03 (4.86–5.14) | 5.03 | 5208.56 / 5208.56 | 1059.30 / 4158.00 | pass |
| timesfm25 | 10 req/s | fastapi | complete | 300/300 | 4841.48 / 16051.49 / 17069.51 | 4.88 (3.74–5.81) | 4.88 | 3716.56 / 3838.56 | 1240.57 / 2484.00 | fail |
| timesfm25 | 10 req/s | native | complete | 300/300 | 3372.35 / 6252.68 / 6814.72 | 6.13 (6.08–6.18) | 6.13 | 3526.56 / 3526.56 | 914.94 / 2496.00 | — |
| timesfm25 | 10 req/s | ray | complete | 300/300 | 7288.52 / 22701.77 / 25230.90 | 4.01 (2.80–5.51) | 4.01 | 3534.56 / 3534.56 | 947.49 / 2496.00 | fail |
| timesfm25 | 10 req/s | triton | complete | 300/300 | 584.80 / 1109.81 / 1251.64 | 9.50 (9.08–10.23) | 9.50 | 4041.38 / 4041.38 | — / — | fail |
| timesfm25 | 10.0 req/s | triton-compiled (optional) | complete | 300/300 | 303.80 / 3999.83 / 4360.53 | 8.71 (7.11–9.82) | 8.71 | 2509.38 / 2509.38 | — / — | fail |
| timesfm25 | 10 req/s | vtsfm-continuous | complete | 300/300 | 227.71 / 385.26 / 437.85 | 9.97 (9.70–10.12) | 9.97 | 5210.56 / 5210.56 | 1116.67 / 4158.00 | pass |
| timesfm25 | 10 req/s | vtsfm-whole | complete | 300/300 | 222.78 / 359.23 / 404.40 | 9.94 (9.61–10.14) | 9.94 | 5208.56 / 5208.56 | 1059.30 / 4158.00 | pass |
| timesfm25 | 20 req/s | fastapi | complete | 300/300 | 6397.12 / 11970.91 / 12725.91 | 5.74 (5.58–5.84) | 5.74 | 3838.56 / 3838.56 | 1240.57 / 2484.00 | fail |
| timesfm25 | 20 req/s | native | complete | 300/300 | 5803.25 / 10872.14 / 11408.76 | 6.13 (6.05–6.18) | 6.13 | 3526.56 / 3526.56 | 914.94 / 2496.00 | — |
| timesfm25 | 20 req/s | ray | complete | 300/300 | 6838.16 / 15497.48 / 19035.07 | 4.99 (4.04–5.74) | 4.99 | 3534.56 / 3534.56 | 947.49 / 2496.00 | fail |
| timesfm25 | 20 req/s | triton | complete | 300/300 | 1191.33 / 1777.77 / 1962.66 | 17.00 (15.28–19.75) | 17.00 | 4041.38 / 4041.38 | — / — | fail |
| timesfm25 | 20.0 req/s | triton-compiled (optional) | complete | 300/300 | 1172.73 / 2242.14 / 2557.43 | 14.55 (13.84–15.13) | 14.55 | 2509.38 / 2509.38 | — / — | fail |
| timesfm25 | 20 req/s | vtsfm-continuous | complete | 300/300 | 431.30 / 694.00 / 768.23 | 18.52 (17.51–19.40) | 18.52 | 5210.56 / 5210.56 | 1116.67 / 4158.00 | fail |
| timesfm25 | 20 req/s | vtsfm-whole | complete | 300/300 | 259.79 / 460.37 / 518.30 | 19.31 (18.77–19.94) | 19.31 | 5208.56 / 5208.56 | 1059.30 / 4158.00 | fail |
| timesfm25 | 40 req/s | fastapi | complete | 300/300 | 9639.74 / 25368.68 / 27226.20 | 4.15 (3.33–5.84) | 4.15 | 3838.56 / 3838.56 | 1240.57 / 2484.00 | fail |
| timesfm25 | 40 req/s | native | complete | 300/300 | 6977.44 / 13114.73 / 13649.31 | 6.16 (6.13–6.18) | 6.16 | 3526.56 / 3526.56 | 914.94 / 2496.00 | — |
| timesfm25 | 40 req/s | ray | complete | 300/300 | 8886.64 / 16169.99 / 17716.44 | 5.51 (4.86–6.01) | 5.51 | 3534.56 / 3550.56 | 970.03 / 2512.00 | fail |
| timesfm25 | 40 req/s | triton | complete | 300/300 | 1233.44 / 2142.63 / 2232.44 | 21.56 (21.34–21.92) | 21.56 | 4041.38 / 4041.38 | — / — | fail |
| timesfm25 | 40.0 req/s | triton-compiled (optional) | complete | 300/300 | 2500.91 / 6276.88 / 7339.02 | 12.91 (10.05–15.21) | 12.91 | 2509.38 / 2509.38 | — / — | fail |
| timesfm25 | 40 req/s | vtsfm-continuous | complete | 300/300 | 971.25 / 2616.21 / 2960.12 | 23.90 (18.08–30.22) | 23.90 | 5210.56 / 5210.56 | 1116.67 / 4158.00 | fail |
| timesfm25 | 40 req/s | vtsfm-whole | complete | 300/300 | 928.35 / 2523.17 / 2778.29 | 23.18 (19.29–37.62) | 23.18 | 5208.56 / 5208.56 | 1059.30 / 4158.00 | fail |
| timesfm25 | 80 req/s | fastapi | complete | 300/300 | 9762.76 / 28927.42 / 31839.90 | 4.41 (2.96–5.92) | 4.41 | 3838.56 / 3838.56 | 1240.57 / 2484.00 | fail |
| timesfm25 | 80 req/s | native | complete | 300/300 | 7622.99 / 14304.51 / 14875.13 | 6.16 (6.15–6.16) | 6.16 | 3526.56 / 3526.56 | 914.94 / 2496.00 | — |
| timesfm25 | 80 req/s | ray | complete | 300/300 | 7387.62 / 15136.47 / 18751.37 | 5.86 (4.77–6.76) | 5.86 | 3550.56 / 3550.56 | 970.03 / 2512.00 | fail |
| timesfm25 | 80 req/s | triton | complete | 300/300 | 1913.62 / 3362.06 / 3515.02 | 21.16 (20.92–21.47) | 21.16 | 4041.38 / 4041.38 | — / — | fail |
| timesfm25 | 80.0 req/s | triton-compiled (optional) | complete | 300/300 | 3442.77 / 10276.88 / 11625.94 | 11.44 (7.68–15.21) | 11.44 | 2509.38 / 2509.38 | — / — | fail |
| timesfm25 | 80 req/s | vtsfm-continuous | complete | 300/300 | 1105.16 / 1748.30 / 1876.75 | 34.86 (32.10–40.27) | 34.86 | 5210.56 / 5210.56 | 1116.67 / 4158.00 | fail |
| timesfm25 | 80 req/s | vtsfm-whole | complete | 300/300 | 1230.76 / 3541.69 / 3801.81 | 24.24 (19.62–43.37) | 24.24 | 5208.56 / 5208.56 | 1059.30 / 4158.00 | fail |
| timesfm25 | 160 req/s | fastapi | complete | 300/300 | 9928.03 / 26730.03 / 29223.71 | 4.59 (3.29–5.82) | 4.59 | 3838.56 / 3838.56 | 1240.57 / 2484.00 | fail |
| timesfm25 | 160 req/s | native | complete | 300/300 | 8046.24 / 14971.76 / 15578.80 | 6.13 (6.12–6.14) | 6.13 | 3526.56 / 3526.56 | 914.94 / 2496.00 | — |
| timesfm25 | 160 req/s | ray | complete | 300/300 | 6118.98 / 10107.03 / 10702.24 | 8.93 (8.83–9.01) | 8.93 | 3550.56 / 3550.56 | 994.45 / 2512.00 | fail |
| timesfm25 | 160 req/s | triton | complete | 300/300 | 2130.20 / 3808.43 / 4085.14 | 21.53 (21.14–22.15) | 21.53 | 4041.38 / 4041.38 | — / — | fail |
| timesfm25 | 160.0 req/s | triton-compiled (optional) | complete | 300/300 | 4168.37 / 13432.02 / 15386.06 | 9.18 (6.21–14.98) | 9.18 | 2509.38 / 2509.38 | — / — | fail |
| timesfm25 | 160 req/s | vtsfm-continuous | complete | 300/300 | 1047.89 / 1863.95 / 2086.99 | 38.57 (35.76–40.27) | 38.57 | 5210.56 / 5210.56 | 1116.67 / 4158.00 | fail |
| timesfm25 | 160 req/s | vtsfm-whole | complete | 300/300 | 1618.11 / 4139.24 / 4444.11 | 24.00 (19.69–42.49) | 24.00 | 5208.56 / 5208.56 | 1059.30 / 4158.00 | fail |
| toto2 | 5 req/s | fastapi | complete | 300/300 | 2136.27 / 6142.66 / 6655.39 | 4.26 (3.81–5.09) | 4.26 | 2556.56 / 3066.56 | 1586.79 / 1784.00 | fail |
| toto2 | 5 req/s | native | complete | 300/300 | 396.93 / 4283.30 / 4825.73 | 4.82 (4.66–4.90) | 4.82 | 2526.56 / 2526.56 | 1334.92 / 1496.00 | — |
| toto2 | 5 req/s | ray | complete | 300/300 | 553.40 / 7471.03 / 8675.81 | 4.14 (3.61–4.92) | 4.14 | 2556.56 / 2560.56 | 1347.77 / 1522.00 | fail |
| toto2 | 5 req/s | triton | complete | 300/300 | 305.49 / 576.80 / 764.86 | 4.93 (4.83–5.09) | 4.93 | 3013.38 / 3019.38 | — / — | fail |
| toto2 | 5.0 req/s | triton-compiled (optional) | complete | 300/300 | 74.71 / 418.19 / 553.65 | 5.05 (4.90–5.17) | 5.05 | 2869.38 / 2869.38 | — / — | fail |
| toto2 | 5 req/s | vtsfm-whole | complete | 300/300 | 81.63 / 245.54 / 293.53 | 5.07 (4.93–5.19) | 5.07 | 2512.56 / 2518.56 | 1321.06 / 1466.00 | pass |
| toto2 | 10 req/s | fastapi | complete | 300/300 | 1978.64 / 3949.12 / 4196.94 | 7.64 (6.96–8.07) | 7.64 | 3066.56 / 3182.56 | 1627.42 / 1860.00 | fail |
| toto2 | 10 req/s | native | complete | 300/300 | 2186.92 / 13674.82 / 16021.42 | 5.23 (3.88–8.18) | 5.23 | 2526.56 / 2526.56 | 1334.92 / 1496.00 | — |
| toto2 | 10 req/s | ray | complete | 300/300 | 4652.40 / 16203.49 / 17019.94 | 4.42 (3.65–7.44) | 4.42 | 2560.56 / 2560.56 | 1347.77 / 1522.00 | fail |
| toto2 | 10 req/s | triton | complete | 300/300 | 542.55 / 801.49 / 857.65 | 9.66 (9.45–9.90) | 9.66 | 3019.38 / 3019.38 | — / — | fail |
| toto2 | 10.0 req/s | triton-compiled (optional) | complete | 300/300 | 1063.75 / 1913.88 / 2158.67 | 8.83 (8.74–8.92) | 8.83 | 2869.38 / 2869.38 | — / — | fail |
| toto2 | 10 req/s | vtsfm-whole | complete | 300/300 | 99.72 / 258.15 / 284.09 | 10.06 (9.74–10.31) | 10.06 | 2518.56 / 2518.56 | 1326.32 / 1466.00 | pass |
| toto2 | 20 req/s | fastapi | complete | 300/300 | 3897.94 / 11420.65 / 13845.53 | 6.86 (5.20–8.17) | 6.86 | 3182.56 / 3252.56 | 1659.92 / 1898.00 | fail |
| toto2 | 20 req/s | native | complete | 300/300 | 4623.31 / 17442.66 / 19935.71 | 6.00 (3.89–8.23) | 6.00 | 2526.56 / 2526.56 | 1334.92 / 1496.00 | — |
| toto2 | 20 req/s | ray | complete | 300/300 | 5599.70 / 12161.33 / 13152.96 | 6.75 (5.49–7.89) | 6.75 | 2560.56 / 2560.56 | 1347.77 / 1522.00 | fail |
| toto2 | 20 req/s | triton | complete | 300/300 | 1784.98 / 3964.59 / 4744.68 | 11.49 (10.20–12.33) | 11.49 | 3019.38 / 3019.38 | — / — | fail |
| toto2 | 20.0 req/s | triton-compiled (optional) | complete | 300/300 | 3385.58 / 6438.60 / 6877.81 | 8.73 (8.48–9.16) | 8.73 | 2869.38 / 2869.38 | — / — | fail |
| toto2 | 20 req/s | vtsfm-whole | complete | 300/300 | 130.31 / 308.76 / 366.57 | 19.73 (18.84–20.30) | 19.73 | 2518.56 / 2518.56 | 1326.32 / 1466.00 | pass |
| toto2 | 40 req/s | fastapi | complete | 300/300 | 6224.62 / 20436.53 / 23417.02 | 5.68 (3.76–8.12) | 5.68 | 3252.56 / 3252.56 | 1659.92 / 1898.00 | fail |
| toto2 | 40 req/s | native | complete | 300/300 | 5051.61 / 9363.52 / 9684.71 | 8.19 (8.00–8.28) | 8.19 | 2526.56 / 2526.56 | 1334.92 / 1496.00 | — |
| toto2 | 40 req/s | ray | complete | 300/300 | 5305.93 / 9306.45 / 9796.91 | 8.19 (8.02–8.45) | 8.19 | 2560.56 / 2562.56 | 1352.50 / 1524.00 | fail |
| toto2 | 40 req/s | triton | complete | 300/300 | 1751.90 / 5846.97 / 6711.14 | 15.68 (10.71–25.63) | 15.68 | 3019.38 / 3019.38 | — / — | fail |
| toto2 | 40.0 req/s | triton-compiled (optional) | complete | 300/300 | 4078.37 / 8456.52 / 9657.89 | 10.48 (8.26–12.15) | 10.48 | 2869.38 / 2869.38 | — / — | fail |
| toto2 | 40 req/s | vtsfm-whole | complete | 300/300 | 161.31 / 900.82 / 992.36 | 34.98 (28.44–39.89) | 34.98 | 2518.56 / 2518.56 | 1326.32 / 1466.00 | fail |
| toto2 | 80 req/s | fastapi | complete | 300/300 | 7097.48 / 20786.12 / 23842.48 | 5.33 (3.86–7.94) | 5.33 | 3252.56 / 3252.56 | 1659.92 / 1898.00 | fail |
| toto2 | 80 req/s | native | complete | 300/300 | 6627.28 / 19927.06 / 22776.49 | 6.14 (4.07–8.28) | 6.14 | 2526.56 / 2526.56 | 1334.92 / 1496.00 | — |
| toto2 | 80 req/s | ray | complete | 300/300 | 5287.86 / 10709.20 / 13296.73 | 7.87 (6.67–8.85) | 7.87 | 2562.56 / 2562.56 | 1352.50 / 1524.00 | fail |
| toto2 | 80 req/s | triton | complete | 300/300 | 1530.30 / 2728.04 / 3015.27 | 25.70 (23.29–27.62) | 25.70 | 3019.38 / 3019.38 | — / — | fail |
| toto2 | 80.0 req/s | triton-compiled (optional) | complete | 300/300 | 3205.52 / 5870.95 / 6491.80 | 14.53 (12.78–15.84) | 14.53 | 2869.38 / 2869.38 | — / — | fail |
| toto2 | 80 req/s | vtsfm-whole | complete | 300/300 | 583.13 / 1977.76 / 2222.78 | 39.65 (28.24–50.35) | 39.65 | 2518.56 / 2518.56 | 1326.32 / 1466.00 | fail |
| toto2 | 160 req/s | fastapi | complete | 300/300 | 9223.72 / 21856.91 / 24961.51 | 5.32 (3.79–8.03) | 5.32 | 3252.56 / 3252.56 | 1659.92 / 1898.00 | fail |
| toto2 | 160 req/s | native | complete | 300/300 | 8058.36 / 17637.70 / 19447.61 | 5.82 (4.81–8.37) | 5.82 | 2526.56 / 2526.56 | 1334.92 / 1496.00 | — |
| toto2 | 160 req/s | ray | complete | 300/300 | 4421.03 / 9158.72 / 10805.19 | 10.23 (8.33–12.47) | 10.23 | 2562.56 / 2562.56 | 1358.81 / 1524.00 | fail |
| toto2 | 160 req/s | triton | complete | 300/300 | 1594.20 / 2869.61 / 3031.63 | 27.52 (27.37–27.78) | 27.52 | 3019.38 / 3019.38 | — / — | fail |
| toto2 | 160.0 req/s | triton-compiled (optional) | complete | 300/300 | 2991.27 / 5501.25 / 5678.15 | 15.80 (15.52–15.98) | 15.80 | 2869.38 / 2869.38 | — / — | fail |
| toto2 | 160 req/s | vtsfm-whole | complete | 300/300 | 1051.81 / 2827.71 / 3187.18 | 33.40 (25.42–50.45) | 33.40 | 2518.56 / 2518.56 | 1326.32 / 1466.00 | fail |

## W4

| Model | Case / offer | Engine | Status | Done/offered | p50 / p95 / p99 ms | req/s (range) | series/s | Warm / peak NVML MiB | Peak allocated / reserved MiB | 500 ms SLO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moirai2 | W4 | fastapi | complete | 300/300 | 15276.81 / 28474.45 / 29909.70 | 3.33 (3.26–3.40) | 6.66 | 3336.56 / 3336.56 | 410.37 / 1980.00 | — |
| moirai2 | W4 | native | complete | 300/300 | 261.66 / 280.96 / 286.86 | 3.78 (3.71–3.83) | 7.57 | 2996.56 / 2996.56 | 83.87 / 1964.00 | — |
| moirai2 | W4 | ray | complete | 300/300 | 6642.68 / 11271.73 / 11746.29 | 8.55 (8.22–8.79) | 17.09 | 3024.56 / 3026.56 | 185.45 / 1986.00 | — |
| moirai2 | W4 | triton | complete | 300/300 | 6483.67 / 12088.30 / 12577.19 | 7.82 (7.77–7.89) | 15.64 | 3487.38 / 3489.38 | — / — | — |
| moirai2 | W4 | vtsfm-whole | complete | 300/300 | 4738.67 / 8497.19 / 8804.81 | 11.17 (10.97–11.31) | 22.34 | 3022.56 / 3024.56 | 177.60 / 1972.00 | — |
| timesfm25 | W4 | fastapi | complete | 300/300 | 43036.08 / 96054.70 / 100557.19 | 1.05 (0.97–1.20) | 2.09 | 3838.56 / 3838.56 | 1238.45 / 2484.00 | — |
| timesfm25 | W4 | native | complete | 300/300 | 697.53 / 723.17 / 746.86 | 1.43 (1.43–1.43) | 2.85 | 3526.56 / 3526.56 | 913.45 / 2496.00 | — |
| timesfm25 | W4 | ray | complete | 300/300 | 17879.73 / 30252.92 / 32763.95 | 3.49 (2.97–4.19) | 6.98 | 3550.56 / 3550.56 | 993.08 / 2512.00 | — |
| timesfm25 | W4 | triton | complete | 300/300 | 13151.63 / 32671.03 / 35316.27 | 3.72 (2.76–4.50) | 7.43 | 4041.38 / 4041.38 | — / — | — |
| timesfm25 | W4 | vtsfm-continuous | complete | 300/300 | 6154.07 / 11450.02 / 11912.67 | 8.43 (8.28–8.52) | 16.86 | 5210.56 / 5214.56 | 1142.14 / 4162.00 | — |
| timesfm25 | W4 | vtsfm-whole | complete | 300/300 | 5075.27 / 9299.98 / 9664.77 | 10.26 (10.03–10.52) | 20.52 | 5208.56 / 5208.56 | 1063.39 / 4158.00 | — |

## W5

| Model | Case / offer | Engine | Status | Done/offered | p50 / p95 / p99 ms | req/s (range) | series/s | Warm / peak NVML MiB | Peak allocated / reserved MiB | 500 ms SLO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moirai2 | metropt-b8-c2048-h96 | fastapi | complete | 300/300 | 75.74 / 81.42 / 85.18 | 13.07 (13.03–13.11) | 104.56 | 3336.56 / 3336.56 | 577.33 / 1980.00 | — |
| moirai2 | metropt-b8-c2048-h96 | native | complete | 300/300 | 51.77 / 54.80 / 61.17 | 19.05 (18.76–19.25) | 152.40 | 2996.56 / 2996.56 | 253.09 / 1964.00 | — |
| moirai2 | metropt-b8-c2048-h96 | ray | complete | 300/300 | 82.59 / 88.64 / 96.25 | 12.00 (11.95–12.06) | 95.99 | 3026.56 / 3026.56 | 261.21 / 1986.00 | — |
| moirai2 | metropt-b8-c2048-h96 | triton | complete | 300/300 | 83.77 / 90.47 / 94.42 | 11.77 (11.72–11.80) | 94.12 | 3489.38 / 3489.38 | — / — | — |
| moirai2 | metropt-b8-c2048-h96 | vtsfm-whole | complete | 300/300 | 67.08 / 72.39 / 78.46 | 14.82 (14.66–15.10) | 118.55 | 3024.56 / 3024.56 | 253.39 / 1972.00 | — |
| moirai2 | metropt-b8-c512-h96 | fastapi | complete | 300/300 | 56.12 / 60.29 / 68.06 | 17.56 (17.43–17.64) | 140.49 | 3336.56 / 3336.56 | 425.91 / 1980.00 | — |
| moirai2 | metropt-b8-c512-h96 | native | complete | 300/300 | 37.03 / 38.24 / 45.76 | 26.78 (26.47–27.10) | 214.26 | 2996.56 / 2996.56 | 100.91 / 1964.00 | — |
| moirai2 | metropt-b8-c512-h96 | ray | complete | 300/300 | 62.89 / 67.35 / 72.03 | 15.79 (15.72–15.90) | 126.33 | 3026.56 / 3026.56 | 109.04 / 1986.00 | — |
| moirai2 | metropt-b8-c512-h96 | triton | complete | 300/300 | 62.61 / 66.37 / 73.53 | 15.81 (15.69–15.90) | 126.45 | 3489.38 / 3489.38 | — / — | — |
| moirai2 | metropt-b8-c512-h96 | vtsfm-whole | complete | 300/300 | 47.93 / 51.50 / 56.52 | 20.75 (20.46–21.21) | 165.97 | 3024.56 / 3024.56 | 101.17 / 1972.00 | — |
| moirai2 | metropt-b8-c7168-h96 | fastapi | complete | 300/300 | 182.37 / 187.81 / 197.80 | 5.43 (5.42–5.44) | 43.48 | 3676.56 / 3676.56 | 1843.44 / 2320.00 | — |
| moirai2 | metropt-b8-c7168-h96 | native | complete | 300/300 | 141.92 / 143.56 / 147.11 | 7.02 (7.02–7.03) | 56.20 | 2996.56 / 2996.56 | 1519.50 / 1964.00 | — |
| moirai2 | metropt-b8-c7168-h96 | ray | complete | 300/300 | 190.82 / 195.58 / 205.08 | 5.22 (5.22–5.23) | 41.78 | 3026.56 / 3026.56 | 1526.92 / 1986.00 | — |
| moirai2 | metropt-b8-c7168-h96 | triton | complete | 300/300 | 197.34 / 208.22 / 212.75 | 5.01 (4.97–5.06) | 40.12 | 3489.38 / 3489.38 | — / — | — |
| moirai2 | metropt-b8-c7168-h96 | vtsfm-whole | complete | 300/300 | 172.05 / 174.97 / 179.30 | 5.80 (5.78–5.81) | 46.38 | 3024.56 / 3024.56 | 1519.96 / 1972.00 | — |
| timesfm25 | metropt-b16-c2048-h96 | fastapi | complete | 300/300 | 224.65 / 482.07 / 494.27 | 3.20 (2.75–3.99) | 51.14 | 3838.56 / 3838.56 | 1597.51 / 2484.00 | — |
| timesfm25 | metropt-b16-c2048-h96 | native | complete | 300/300 | 172.68 / 177.50 / 191.67 | 5.76 (5.74–5.79) | 92.11 | 3526.56 / 3526.56 | 1272.89 / 2496.00 | — |
| timesfm25 | metropt-b16-c2048-h96 | ray | complete | 300/300 | 227.64 / 461.93 / 481.85 | 3.70 (3.00–4.39) | 59.20 | 3550.56 / 3550.56 | 1280.64 / 2512.00 | — |
| timesfm25 | metropt-b16-c2048-h96 | triton | complete | 300/300 | 234.51 / 260.39 / 302.03 | 4.18 (4.03–4.30) | 66.91 | 4041.38 / 4041.38 | — / — | — |
| timesfm25 | metropt-b16-c2048-h96 | vtsfm-continuous | complete | 300/300 | 148.93 / 251.12 / 260.03 | 5.78 (4.54–6.73) | 92.52 | 5214.56 / 5214.56 | 1562.17 / 4162.00 | — |
| timesfm25 | metropt-b16-c2048-h96 | vtsfm-whole | complete | 300/300 | 145.79 / 158.84 / 167.24 | 6.79 (6.76–6.82) | 108.71 | 5208.56 / 5208.56 | 1562.28 / 4158.00 | — |
| timesfm25 | metropt-b16-c512-h96 | fastapi | complete | 300/300 | 142.83 / 308.58 / 315.90 | 6.03 (4.79–6.94) | 96.45 | 3838.56 / 3838.56 | 1312.72 / 2484.00 | — |
| timesfm25 | metropt-b16-c512-h96 | native | complete | 300/300 | 104.12 / 109.50 / 127.43 | 9.51 (9.44–9.57) | 152.19 | 3526.56 / 3526.56 | 986.34 / 2496.00 | — |
| timesfm25 | metropt-b16-c512-h96 | ray | complete | 300/300 | 147.40 / 309.60 / 318.61 | 5.41 (3.83–6.82) | 86.48 | 3550.56 / 3550.56 | 994.47 / 2512.00 | — |
| timesfm25 | metropt-b16-c512-h96 | triton | complete | 300/300 | 156.99 / 311.04 / 318.08 | 4.73 (3.39–6.66) | 75.69 | 4041.38 / 4041.38 | — / — | — |
| timesfm25 | metropt-b16-c512-h96 | vtsfm-continuous | complete | 300/300 | 75.60 / 159.64 / 171.40 | 10.00 (6.74–13.22) | 160.05 | 5214.56 / 5214.56 | 1059.23 / 4162.00 | — |
| timesfm25 | metropt-b16-c512-h96 | vtsfm-whole | complete | 300/300 | 72.66 / 81.76 / 89.63 | 13.58 (13.49–13.68) | 217.24 | 5208.56 / 5208.56 | 1059.22 / 4158.00 | — |
| timesfm25 | metropt-b16-c7168-h96 | fastapi | complete | 300/300 | 621.33 / 1110.52 / 1124.27 | 1.38 (1.34–1.45) | 22.15 | 4118.56 / 4118.56 | 2551.08 / 2764.00 | — |
| timesfm25 | metropt-b16-c7168-h96 | native | complete | 300/300 | 535.52 / 555.32 / 568.39 | 1.86 (1.85–1.87) | 29.74 | 3526.56 / 3526.56 | 2237.08 / 2496.00 | — |
| timesfm25 | metropt-b16-c7168-h96 | ray | complete | 300/300 | 642.45 / 1043.98 / 1089.88 | 1.46 (1.31–1.55) | 23.36 | 3550.56 / 3550.56 | 2244.20 / 2512.00 | — |
| timesfm25 | metropt-b16-c7168-h96 | triton | complete | 300/300 | 651.01 / 1146.09 / 1219.83 | 1.29 (1.18–1.56) | 20.64 | 4041.38 / 4041.38 | — / — | — |
| timesfm25 | metropt-b16-c7168-h96 | vtsfm-continuous | complete | 300/300 | 464.66 / 706.34 / 726.97 | 1.97 (1.77–2.13) | 31.48 | 5214.56 / 5214.56 | 3281.73 / 4162.00 | — |
| timesfm25 | metropt-b16-c7168-h96 | vtsfm-whole | complete | 300/300 | 458.25 / 723.58 / 733.26 | 1.86 (1.60–2.18) | 29.68 | 5208.56 / 5208.56 | 3282.22 / 4158.00 | — |

## W3 highest tested passing offer

All three repeats must fully complete at a p99 of 500 ms or less.

| Model | Engine | Highest passing offer (req/s) |
| --- | --- | --- |
| moirai2 | fastapi | 20 |
| moirai2 | ray | 20 |
| moirai2 | triton | 40 |
| moirai2 | vtsfm-whole | 80 |
| timesfm25 | fastapi | — |
| timesfm25 | ray | — |
| timesfm25 | triton | — |
| timesfm25 | triton-compiled | — |
| timesfm25 | vtsfm-continuous | 10 |
| timesfm25 | vtsfm-whole | 10 |
| toto2 | fastapi | — |
| toto2 | ray | — |
| toto2 | triton | — |
| toto2 | triton-compiled | — |
| toto2 | vtsfm-whole | 20 |

## Startup observations

HTTP times are seconds from server launch. Native construction is one observation per reference.

| Model | Engine | Round | Readiness s | First correct reply s | Native model construction s | Loaded NVML MiB |
| --- | --- | --- | --- | --- | --- | --- |
| moirai2 | native | — | — | — | 6.53 | — |
| moirai2 | vtsfm-whole | 1 | 29.08 | 29.47 | — | 1090.56 |
| moirai2 | fastapi | 1 | 7.55 | 8.00 | — | 1090.56 |
| moirai2 | ray | 1 | 16.01 | 16.48 | — | 1090.56 |
| moirai2 | triton | 1 | 19.10 | 19.53 | — | 1577.38 |
| moirai2 | fastapi | 2 | 7.54 | 7.97 | — | 1090.56 |
| moirai2 | ray | 2 | 15.88 | 16.34 | — | 1090.56 |
| moirai2 | triton | 2 | 18.85 | 19.30 | — | 1577.38 |
| moirai2 | vtsfm-whole | 2 | 29.57 | 29.95 | — | 1090.56 |
| moirai2 | ray | 3 | 15.84 | 16.28 | — | 1090.56 |
| moirai2 | triton | 3 | 19.11 | 19.56 | — | 1577.38 |
| moirai2 | vtsfm-whole | 3 | 29.57 | 29.95 | — | 1090.56 |
| moirai2 | fastapi | 3 | 7.54 | 7.96 | — | 1090.56 |
| timesfm25 | native | — | — | — | 4.58 | — |
| timesfm25 | vtsfm-whole | 1 | 38.09 | 38.50 | — | 1992.56 |
| timesfm25 | vtsfm-continuous | 1 | 26.61 | 27.02 | — | 1992.56 |
| timesfm25 | fastapi | 1 | 5.66 | 6.10 | — | 1992.56 |
| timesfm25 | ray | 1 | 20.27 | 20.72 | — | 1992.56 |
| timesfm25 | triton | 1 | 7.55 | 8.56 | — | 2479.38 |
| timesfm25 | triton-compiled | 1 | 7.30 | 8.06 | — | 2449.38 |
| timesfm25 | vtsfm-continuous | 2 | 32.59 | 33.00 | — | 1992.56 |
| timesfm25 | fastapi | 2 | 8.05 | 8.49 | — | 1992.56 |
| timesfm25 | ray | 2 | 13.51 | 13.96 | — | 1992.56 |
| timesfm25 | triton | 2 | 7.04 | 7.53 | — | 2479.38 |
| timesfm25 | triton-compiled | 2 | 7.30 | 7.85 | — | 2449.38 |
| timesfm25 | vtsfm-whole | 2 | 29.07 | 29.48 | — | 1992.56 |
| timesfm25 | fastapi | 3 | 5.53 | 5.98 | — | 1992.56 |
| timesfm25 | ray | 3 | 24.00 | 24.79 | — | 1992.56 |
| timesfm25 | triton | 3 | 11.09 | 11.56 | — | 2479.38 |
| timesfm25 | triton-compiled | 3 | 9.57 | 10.47 | — | 2449.38 |
| timesfm25 | vtsfm-whole | 3 | 45.67 | 46.10 | — | 1992.56 |
| timesfm25 | vtsfm-continuous | 3 | 42.66 | 43.35 | — | 1992.56 |
| toto2 | native | — | — | — | 10.78 | — |
| toto2 | vtsfm-whole | 1 | 73.20 | 73.60 | — | 2390.56 |
| toto2 | fastapi | 1 | 11.61 | 12.09 | — | 2388.56 |
| toto2 | ray | 1 | 38.92 | 39.85 | — | 2388.56 |
| toto2 | triton | 1 | 22.95 | 23.78 | — | 2875.38 |
| toto2 | triton-compiled | 1 | 8.80 | 9.41 | — | 2853.38 |
| toto2 | fastapi | 2 | 11.54 | 12.02 | — | 2388.56 |
| toto2 | ray | 2 | 22.50 | 23.02 | — | 2388.56 |
| toto2 | triton | 2 | 20.93 | 21.40 | — | 2875.38 |
| toto2 | triton-compiled | 2 | 8.80 | 9.42 | — | 2853.38 |
| toto2 | vtsfm-whole | 2 | 33.58 | 34.22 | — | 2390.56 |
| toto2 | ray | 3 | 34.98 | 35.59 | — | 2388.56 |
| toto2 | triton | 3 | 24.46 | 25.23 | — | 2875.38 |
| toto2 | triton-compiled | 3 | 8.80 | 9.42 | — | 2853.38 |
| toto2 | vtsfm-whole | 3 | 41.14 | 41.78 | — | 2390.56 |
| toto2 | fastapi | 3 | 15.57 | 16.05 | — | 2388.56 |

## Candidate gaps for attribution

A baseline must beat the best matched vTSFM mode by at least 10% in one metric. These candidates still need profiling and issue links. Comparison uses fully completed HTTP cells with identical repeat plans and at least three distinct launch positions per engine.

- timesfm25 W1. fastapi leads vtsfm-whole by 32.4% on `peak_nvml_mib`.
- timesfm25 W1. ray leads vtsfm-whole by 32.4% on `peak_nvml_mib`.
- timesfm25 W1. triton leads vtsfm-whole by 22.9% on `peak_nvml_mib`.
- timesfm25 W1. triton-compiled leads vtsfm-whole by 51.8% on `peak_nvml_mib`.
- timesfm25 W2. fastapi leads vtsfm-whole by 32.4% on `peak_nvml_mib`.
- timesfm25 W2. ray leads vtsfm-whole by 32.4% on `peak_nvml_mib`.
- timesfm25 W2. triton leads vtsfm-whole by 22.9% on `peak_nvml_mib`.
- timesfm25 W3, offer 5 req/s. fastapi leads vtsfm-whole by 28.6% on `peak_nvml_mib`.
- timesfm25 W3, offer 5 req/s. ray leads vtsfm-whole by 32.1% on `peak_nvml_mib`.
- timesfm25 W3, offer 5 req/s. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- timesfm25 W3, offer 5 req/s. triton-compiled leads vtsfm-whole by 51.8% on `peak_nvml_mib`.
- timesfm25 W3, offer 10 req/s. fastapi leads vtsfm-whole by 26.3% on `peak_nvml_mib`.
- timesfm25 W3, offer 10 req/s. ray leads vtsfm-whole by 32.1% on `peak_nvml_mib`.
- timesfm25 W3, offer 10 req/s. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- timesfm25 W3, offer 10 req/s. triton-compiled leads vtsfm-whole by 51.8% on `peak_nvml_mib`.
- timesfm25 W3, offer 20 req/s. fastapi leads vtsfm-whole by 26.3% on `peak_nvml_mib`.
- timesfm25 W3, offer 20 req/s. ray leads vtsfm-whole by 32.1% on `peak_nvml_mib`.
- timesfm25 W3, offer 20 req/s. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- timesfm25 W3, offer 20 req/s. triton-compiled leads vtsfm-whole by 51.8% on `peak_nvml_mib`.
- timesfm25 W3, offer 40 req/s. fastapi leads vtsfm-whole by 26.3% on `peak_nvml_mib`.
- timesfm25 W3, offer 40 req/s. ray leads vtsfm-whole by 31.8% on `peak_nvml_mib`.
- timesfm25 W3, offer 40 req/s. triton leads vtsfm-whole by 15.1% on `p95_ms`.
- timesfm25 W3, offer 40 req/s. triton leads vtsfm-whole by 19.6% on `p99_ms`.
- timesfm25 W3, offer 40 req/s. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- timesfm25 W3, offer 40 req/s. triton-compiled leads vtsfm-whole by 51.8% on `peak_nvml_mib`.
- timesfm25 W3, offer 80 req/s. fastapi leads vtsfm-whole by 26.3% on `peak_nvml_mib`.
- timesfm25 W3, offer 80 req/s. ray leads vtsfm-whole by 31.8% on `peak_nvml_mib`.
- timesfm25 W3, offer 80 req/s. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- timesfm25 W3, offer 80 req/s. triton-compiled leads vtsfm-whole by 51.8% on `peak_nvml_mib`.
- timesfm25 W3, offer 160 req/s. fastapi leads vtsfm-whole by 26.3% on `peak_nvml_mib`.
- timesfm25 W3, offer 160 req/s. ray leads vtsfm-whole by 31.8% on `peak_nvml_mib`.
- timesfm25 W3, offer 160 req/s. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- timesfm25 W3, offer 160 req/s. triton-compiled leads vtsfm-whole by 51.8% on `peak_nvml_mib`.
- timesfm25 W4. fastapi leads vtsfm-whole by 26.3% on `peak_nvml_mib`.
- timesfm25 W4. ray leads vtsfm-whole by 31.8% on `peak_nvml_mib`.
- timesfm25 W4. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- timesfm25 metropt-b16-c2048-h96. fastapi leads vtsfm-whole by 26.3% on `peak_nvml_mib`.
- timesfm25 metropt-b16-c2048-h96. ray leads vtsfm-whole by 31.8% on `peak_nvml_mib`.
- timesfm25 metropt-b16-c2048-h96. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- timesfm25 metropt-b16-c512-h96. fastapi leads vtsfm-whole by 26.3% on `peak_nvml_mib`.
- timesfm25 metropt-b16-c512-h96. ray leads vtsfm-whole by 31.8% on `peak_nvml_mib`.
- timesfm25 metropt-b16-c512-h96. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- timesfm25 metropt-b16-c7168-h96. fastapi leads vtsfm-whole by 20.9% on `peak_nvml_mib`.
- timesfm25 metropt-b16-c7168-h96. ray leads vtsfm-whole by 31.8% on `peak_nvml_mib`.
- timesfm25 metropt-b16-c7168-h96. triton leads vtsfm-whole by 22.4% on `peak_nvml_mib`.
- toto2 W1. triton-compiled leads vtsfm-whole by 56.3% on `p95_ms`.
- toto2 W1. triton-compiled leads vtsfm-whole by 57.3% on `p99_ms`.
- toto2 W1. triton-compiled leads vtsfm-whole by 84.1% on `request_s`.
- toto2 W2. triton leads vtsfm-whole by 11.9% on `p95_ms`.
- toto2 W2. triton leads vtsfm-whole by 13.7% on `p99_ms`.

## Evidence gaps and failures


## Source runs

- `/home/vinli0921/vtsfm-issue51-current/runs/matrix-moirai2-20261129T042525Z/raw` · moirai2 · `e52b55531dbdd8624d6e211a5bc8ab12b707d2cc` · NVIDIA A100-SXM4-40GB · driver 595.91.07 · torch 2.14.0+cu130, vllm 0.33.0, transformers 5.20.2, numpy 1.26.4, fastapi 0.136.3, uvicorn 0.54.0, uni2ts 2.0.0 · checkpoint `30f43ff08c8494f4943ae1521e9d4e94a0fbb389`.
- `/home/vinli0921/vtsfm-issue51-current/runs/matrix-timesfm25-20261129T050501Z/raw` · timesfm25 · `e52b55531dbdd8624d6e211a5bc8ab12b707d2cc` · NVIDIA A100-SXM4-40GB · driver 595.91.07 · torch 2.14.0+cu130, vllm 0.33.0, transformers 5.20.2, numpy 2.3.5, fastapi 0.136.3, uvicorn 0.54.0, timesfm 3.0.2 · checkpoint `1d952420fba87f3c6dee4f240de0f1a0fbc790e3`.
- `/home/vinli0921/vtsfm-issue51-current/runs/matrix-toto2-20261129T065137Z/raw` · toto2 · `e52b55531dbdd8624d6e211a5bc8ab12b707d2cc` · NVIDIA A100-SXM4-40GB · driver 595.91.07 · torch 2.14.0+cu130, vllm 0.33.0, transformers 5.20.2, numpy 2.3.5, fastapi 0.136.3, uvicorn 0.54.0, toto-2 2.0.0 · checkpoint `a7bab288f5e95f8606f8306f86659357e1c001ef`.
