# TimesFM full-forecast graphs over HTTP

The experimental `--timesfm-forecast-mode` option selects a dense or paged
forecast inside the TimesFM vLLM V1 pooling worker. Use the pinned Linux
TimesFM environment and a compatible NVIDIA GPU.

The [November 17 A100 HTTP benchmark](baselines/2026-11-17-timesfm-graph-http/README.md)
reports the earlier implementation's latency, throughput, GPU memory and
native forecast parity. Current graph modes require `split-linear`. Leave
`VTSFM_TIMESFM_FLIP_LAYOUT` unset or set it to `split-linear`.

```bash
./scripts/serve.sh --adapter timesfm25 --timesfm-forecast-mode dense-graph --port 8001
```

Select `paged-graph` for the paged backend. The corresponding `dense-eager`
and `paged-eager` modes use the same fixed forecast owner and numerical body
with ordinary eager execution. The `POST /pooling` request and response schema
is the standard TimesFM schema. The fixed shape defaults to two finite,
512-value histories and a 1,024-point horizon.

To serve five finite 512-value histories with a 96-point horizon, select
the dense mode and specify the shape.

```bash
./scripts/serve.sh --adapter timesfm25 --timesfm-forecast-mode dense-graph \
  --timesfm-forecast-shape 5 512 96 --port 8001
```

Both shapes capture one request. The two-series graph uses two rows per
linear projection for each sign, including during continuation. The
five-series graph uses five rows per sign and finishes in one prefill.
Both signs share attention. The corresponding eager modes run the same
operations without replay. All modes support every quantile subset.

Those two shapes use one scheduling slot. To combine single-series
requests with finite 2,048-value histories and a 96-point horizon, use
the dense four-row shape.

```bash
./scripts/serve.sh --adapter timesfm25 --timesfm-forecast-mode dense-graph \
  --timesfm-forecast-shape 4 2048 96 --max-num-seqs 4 --forecast-batch-rows 16 --port 8001
```

The four-row graph captures four independent one-series requests. It can
serve one to four such requests per call. For smaller groups, the worker
repeats one history to fill unused rows and discards the extra forecasts.
Each projection still processes one series per sign.

A single four-series request or two two-series requests have different
projection sizes. The worker routes these calls, larger groups, ragged
histories and other unmatched shapes to [ordinary eager forecasting](timesfm-full-graph.md#serving-with-strict-native-parity).
If every request qualifies, that path can still batch attention. Otherwise
it runs two decodes per request. The four-slot limit and numerical admission
checks apply to both routes. Forecast-block scheduling uses a separate
serving configuration.

## Dynamic graphs (experimental)

`--timesfm-forecast-mode dense-dynamic` captures graphs while serving instead
of one fixed shape at startup. It takes no `--timesfm-forecast-shape` and
keeps the ordinary slot count and row limit.

```bash
./scripts/serve.sh --adapter timesfm25 --timesfm-forecast-mode dense-dynamic \
  --max-num-seqs 4 --forecast-batch-rows 16 --port 8001
```

A call layout is the rows of each request in the call, the context length
in whole 32-point patches and the horizon in whole 128-step output blocks.
A layout runs eagerly twice. Its third call
builds a dense fixed owner inside that request, which adds the capture time to
that one request. While calls arrive back to back (less than 20 ms since the
last call ended), the capture waits for an idle moment or the layout's ninth
call. The worker keeps the 16 most recently used owners
(`VTSFM_TIMESFM_FORECAST_GRAPH_LIMIT`, 1 to 64) and closes the least recent
one first. A capture is skipped when less than 2 GiB of device memory is free
or when it runs out of memory, and that layout stays eager.
Each owner captures and replays on a CUDA stream of its own, created outside
PyTorch's pool of 32 stream handles. PyTorch caches a cuBLAS workspace per
stream, and destroying a graph clears the workspaces of its capture stream, so
owners that shared a stream lost the workspace their graphs still used when one
of them was evicted. A closed owner's stream goes back to a free list for the
next capture, so at most the owner limit plus one streams are created.

Nearby calls share an owner and keep each request's own padding and
normalization. Replays were bit-identical to eager forecasts in isolated
checks; after many captures and evictions, some differed from eager by up to
1.7e-5 (inside the 1e-4 parity tolerance), for a reason not yet known.
A shorter history pads on the left to a whole patch, as it does alone, and
the owner reads that padding as NaN. A horizon rounds up to whole output
blocks and the response keeps its own steps. Single-series requests round up
to a power of two by repeating one history. Context lengths in different
patch counts never share an owner, because extra left padding changes
TimesFM normalization. More than 16 rows and unseen layouts use ordinary
eager forecasting. Resident owners hold GPU memory
outside the numerical admission envelope, and this mode has no measured
memory ceiling yet. Unlike the fixed modes, it keeps the wider eager FP32
admission ceiling (for example 16 slots) because replays match the eager
forecast within the parity tolerance, although that ceiling's measured peak excludes the resident owners;
only the 2 GiB free-memory check and the out-of-memory fallback guard them.
When free memory is below 2 GiB, a layout due for capture keeps the resident
owners, runs eagerly and is retried after the usual eager calls; only a
capture that runs out of memory keeps its layout eager for the life of the
server.

To avoid capturing inside the first requests, `VTSFM_TIMESFM_FORECAST_GRAPH_WARM`
lists layouts to capture before the worker is ready, for example
`1x512x128,1+1x512x128,4x2048x256`: the rows of each request in the call joined
by `+`, then the context on the 32-point patch grid (at most 8192) and the
horizon on the 128-point block grid (at most 1024). The snapshot's
`replays_by_layout` uses the same form, most used first, so the layouts of one
run can seed the next launch. A layout has at most 16 rows, and one-row requests
appear only in groups of 1, 2, 4, 8 or 16, because serving rounds other groups
up and they would never replay. The list needs dense-dynamic mode, may not repeat
a layout or exceed the graph limit, and the smallest request that maps to each
layout (context 31 points and horizon 127 points shorter) must pass this
server's admission limits; an invalid list fails at launch. Startup captures use
the request capture path with a zero example and three warmups. Below 2 GiB
free a layout is skipped and may be captured later; a capture that runs out of
memory marks its layout failed; any other error releases every owner and fails
the launch. The snapshot reports `startup_captures` and `startup_seconds`.
Afterwards they are ordinary cache entries. List the most used layouts first:
the last listed layout is evicted first.

The worker builds and warms one fixed owner after model loading
and before readiness. A startup check requires at least 512 MiB of device
headroom for owner setup. This is separate from numerical transport admission
and from vLLM's GPU memory utilization setting. Worker shutdown destroys the
graph before freeing its fixed buffers and paged leases.

The worker graph covers the complete numerical forecast. vLLM handles request
parsing, routing, scheduling, result packing and HTTP I/O. Inputs are validated
and copied into fixed buffers, and each replay returns a separately owned result
for the pooling copy stream. A disconnect releases the request through vLLM's
normal lifecycle. If the worker has already started that forecast, it can finish
the numerical work before serving the next request.

The experiment uses FP32, disables TF32, and sets Triton's IEEE precision for
paged modes. If the environment selects compilation or TF32, select
`--forecast-execution eager --forecast-precision fp32` for this experiment.
Use fixed weights throughout the worker lifetime. GPU resource
usage includes any retained graph pools and the paged KV pool, including while
handling eager fallback requests.

## Validation and benchmark

Use the pinned checkpoint and prepared AssetOpsBench fixture on an idle Linux
GPU. The harness starts a fresh loopback server for each mode in each round. It
checks nine-quantile outputs, item IDs, A→B→A requests and eager fallback against
an independent native reference. Worker counters verify the selected route and
the number of graph replays during the timed phase.

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=4 TRITON_F32_DEFAULT=ieee PYTHONPATH=src:tests:.
export VTSFM_RUN_TIMESFM_NATIVE_KV=1 VTSFM_RUN_TIMESFM_LIFECYCLE=1
export VTSFM_TIMESFM_FLIP_LAYOUT=split-linear
.venv-timesfm25/bin/python -m pytest tests/test_timesfm_lifecycle.py -k graph_owner -q
.venv-timesfm25/bin/python -m benchmarks.timesfm_graph_http \
  --backend all --requests 100 --warmups 5 --repetitions 4 \
  --data-dir data --output results/timesfm-http-graphs-NEW
```

Latency runs from the pre-encoded HTTP POST through decoding the response JSON.
Each client keeps one connection and sends one request at a time. Start-to-ready
time, worker setup and first-request latency are saved separately. The harness
records Torch allocator counters and whole-device NVML memory throughout the
steady-state measurements.

For B5/C512/H96, use the TimesFM five-signal AssetOpsBench case manifest and
its archived native FP32 outputs. The harness compares ordinary
`split-linear` eager serving with `dense-eager` and `dense-graph` using
the same projection policy. It regenerates the official reference,
runs changed-input and fallback probes at `atol=rtol=1e-4`, and reverses server
and client-count order for the second repetition.

```bash
.venv-timesfm25/bin/python -m benchmarks.timesfm_chiller_graph_http \
  --cases /path/to/archived-native/cases.json \
  --archived-native /path/to/archived-native/native.json \
  --clients 1 4 --requests 100 --warmups 5 --output results/timesfm-chiller-http-new
```

On the A100 at `06b018a`, dense and paged graphs both served a new request
after a queued disconnect and after a disconnect inside the worker. Each also
served an eager B16/C8192/H1024 fallback with its graph resident, then reused
the same graph. Peak Torch allocation during that fallback was **3,760 MiB**
for dense and **3,801 MiB** for paged. The [lifecycle results](baselines/2026-11-17-timesfm-graph-http/README.md#disconnect-and-maximum-size-fallback)
record the revision, replay counts and evidence archive.
