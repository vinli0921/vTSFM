# Moirai single-client HTTP follow-up

This follows up on the [Moirai W1 throughput gap](https://github.com/vinli0921/vTSFM/issues/122)
in the cross-engine benchmark. W1 rotates four Chiller 6 supply-temperature
histories from the pinned AssetOpsBench fixture (B1/C2048/H96, nine quantiles),
with one closed-loop client. W2 uses B8/C2048/H96 with the same client. W3
replays the W1 shapes with seeded Poisson arrivals at 80 offered requests/s.

## Reproduction

Use the pinned Moirai environment on an idle A100. These commands prepare the
workload manifest from AssetOpsBench's pinned
`src/couchdb/scenarios_data/shared/iot/chiller_6.json` file (see
[the cross-engine benchmark guide](../../../benchmarks/engines/README.md)) and
compare whole-forecast vTSFM with the independent native FastAPI service. Both
vTSFM HTTP arms use four active slots and whole-forecast fusion. The additional
Moirai arm opts into the adapter's existing eager FP32 univariate attention.

```bash
export PYTHONPATH=src:tests:.
.venv-moirai2/bin/python -m benchmarks.engines.workloads --adapter moirai2 \
  --chiller-file "$AOB_ROOT/src/couchdb/scenarios_data/shared/iot/chiller_6.json" \
  --out results/moirai-w1-cases.json
.venv-moirai2/bin/python -m benchmarks.engines.run --adapter moirai2 \
  --cases results/moirai-w1-cases.json --output results/moirai-w1-json \
  --engines fastapi vtsfm-whole vtsfm-moirai-univariate \
  --workloads w1 w2 w3 --rates 80 --rounds 3 --requests 100
.venv-moirai2/bin/python -m benchmarks.engines.run --adapter moirai2 \
  --cases results/moirai-w1-cases.json --output results/moirai-w1-compact \
  --reference-dir results/moirai-w1-json --engines vtsfm-whole fastapi \
  --payload-form base64 --workloads w1 --rounds 3 --requests 100
```

Inputs are encoded before timing. The HTTP boundary runs from submission
through JSON response decoding, with scheduled-offer latency for W3.
Startup, warmup, and numerical comparisons are outside timing. The harness
rotates backend order, reuses each round's logical request trace, and checks
every timed response against independent native at `atol=rtol=1e-4`.
Compact input uses the same precision and logical request data.

## Exact-main baseline

The exact-main reproduction at `e3cef7c8` used one A100-SXM4-40GB (driver
595.91.07), vLLM 0.33.0 V1, Torch 2.14.0+cu130, uni2ts 2.0.0, eager FP32,
and TF32 off. All 100 timed requests per point completed in each of three
rounds. Values are the median of the per-round measurements.

| W1 mode | Requests/s | p50 | p95 |
| --- | ---: | ---: | ---: |
| Native direct | 25.07 | 39.22 ms | 42.01 ms |
| Native FastAPI | 23.53 | 41.89 ms | 44.44 ms |
| vTSFM upstream attention | 23.36 | 42.68 ms | 44.40 ms |

This fresh baseline reproduced a 0.7% throughput gap on W1. On W2,
native FastAPI and vTSFM delivered 12.97 and 14.74 requests/s. On W3 they
delivered 23.49 and 75.59 requests/s.

## Request-stage attribution

A separate run traced 30 closed-loop W1 requests per server. The values
below are medians of same-request spans. The spans are inclusive and can
overlap. Instrumentation increased latency, so use the untraced results
for serving comparisons.

| W1 stage | Native FastAPI | vTSFM upstream attention |
| --- | ---: | ---: |
| HTTP handler | 60.15 ms | 60.36 ms |
| Upstream model forward | 53.09 ms | 50.85 ms |
| Handler time outside that request's model forward | 7.03 ms | 9.73 ms |
| Request JSON decoding | 0.735 ms | 0.730 ms |
| Adapter input validation | 0.413 ms across two calls | 0.211 ms |
| Forecast wrapper construction | 0.859 ms, 30 calls | 0 calls |
| vLLM scheduler | — | 0.150 ms across two calls |
| GPU host-to-device copy time | 0.021 ms | 0.028 ms |
| GPU device-to-host copy time | 0.054 ms | 0.055 ms |

vTSFM's cached wrapper avoided construction on every traced request.
The wider vLLM request path consumed that saving. Worker input preparation
and pooling took 0.865 ms and 0.769 ms in inclusive host spans. vTSFM and
FastAPI reported 1.060 ms and 0.934 ms in host CUDA copy calls and similar
device copy time. The trace puts the current scheduler and actual transfers
below the gap in time outside the model forward.

A separate 20-request-per-server trace omitted Nsight and timed the response
encoders directly. Median JSON rendering took 0.556 ms in FastAPI and
0.116 ms in vTSFM. vLLM's response formatting and routing are outside that
encoding span.

## Untraced attention comparison

Revision `5cce8ed` adds a benchmark arm for the existing univariate mode.
Univariate rows allow Moirai to remove the constant variate bias from
attention and use fused SDPA. The run rotated three engines over three
rounds per workload. Entries are medians of per-round results.

| Workload | FastAPI req/s | vTSFM upstream req/s | vTSFM univariate req/s | vTSFM upstream p95 | vTSFM univariate p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 | 24.05 | 23.47 | 25.48 | 43.58 ms | 41.26 ms |
| W2 | 12.99 | 14.81 | 16.39 | 69.72 ms | 63.50 ms |
| W3 at 80 offered req/s | 23.92 | 77.85 | 76.54 | 153.12 ms | 108.94 ms |

Univariate led FastAPI by 6.0% on W1 and led the upstream vTSFM arm by
8.6%. FastAPI ran upstream attention, so only `vtsfm-whole` versus FastAPI
is a matched-kernel server comparison; the univariate arm changes the
attention kernel in addition to the server. Univariate was ahead of both
controls in every W1 rotation. FastAPI's W1 p95 was 42.93 ms. On W2,
univariate improved vTSFM throughput by 10.6%.
On W3, it reduced p95 by 28.9%, completed every request, and met the
500 ms p99 SLO in every round. The finite-burst throughput median was
1.7% lower. In these points throughput depends on the drain after the last
scheduled request, which varied across replays. The sampled vTSFM peak fell
84 MiB in each workload.

Two longer W3 replays used 200 requests per point and reversed the engine
order. As above, table entries summarize the two per-round measurements by
their median (their two-round mean; two rounds are supplementary and below
the three-round threshold for complete report cells). At 80 offered requests/s
the two paths delivered effectively the same throughput, with lower tail
latency under univariate attention. At 160 offered requests/s, univariate
delivered 10.2% more throughput and 21.8% lower p95. Both arms missed the
500 ms p99 SLO at 160. All 1,600 requests across both rates passed native
parity at the unchanged tolerance.

| W3 offer rate | Upstream req/s | Univariate req/s | Upstream p95 | Univariate p95 |
| --- | ---: | ---: | ---: | ---: |
| 80 req/s | 75.23 | 75.21 | 136.43 ms | 104.96 ms |
| 160 req/s | 91.16 | 100.42 | 873.55 ms | 682.99 ms |

All 2,700 timed HTTP requests completed and passed native parity at
`atol=rtol=1e-4`. The univariate arm compared 2,592,000 values in its
900 requests. Its largest absolute error, `5.87e-4` on W2, satisfied the
combined tolerance.

Univariate attention also passed all six manual integration cases
(2,826 values). A separate five-signal AssetOpsBench correctness sweep at
B5/C512/H96 passed four signals. On Chiller 6 condenser water flow, univariate
missed 74 of 4,320 values at the same tolerance (maximum absolute error
`0.01660`). Upstream attention matched native bit for bit across all 21,600
values. The benchmark's Chiller 6 workload uses supply temperature, which
passed in both studies. Upstream attention remains the serving default and
the qualified choice for all five signals. To select the measured W1 mode:

```bash
VTSFM_MOIRAI_ATTENTION=univariate ./scripts/serve.sh --adapter moirai2 \
  --forecast-execution eager --forecast-precision fp32
```

## Compact input

The compact format reduced a representative W1 body from about 37.6 kB to
11.2 kB. It did not bring the upstream vTSFM mode to parity with FastAPI.
The JSON figures are the contemporaneous controls above. Both compact
servers used the same FP32 input values, and all 600 timed responses
matched native bit for bit.

| W1 engine | JSON req/s | Compact req/s | JSON p95 | Compact p95 |
| --- | ---: | ---: | ---: | ---: |
| Native FastAPI | 24.05 | 24.47 | 42.93 ms | 42.13 ms |
| vTSFM upstream attention | 23.47 | 23.57 | 43.58 ms | 44.48 ms |
