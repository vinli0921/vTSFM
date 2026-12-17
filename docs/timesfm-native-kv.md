# TimesFM native-attention/KV feasibility (#14)

This opt-in experiment executes TimesFM through vLLM's Triton attention backend,
official physical KV allocator and `KVCacheManager`. It does **not** implement
native `GPUModelRunner`/EngineCore scheduling or a new HTTP mode. Normal serving
and forecast-block serving are unchanged.

The [original investigation](baselines/2026-11-12-native-kv/README.md) records the
first prototype and its immutable source revisions. The
[combined follow-up](baselines/2026-11-12-native-kv/combined.md) records the matched
forecast and attention-diagnostic results. The current experiment uses
PR #61's optimized block executor, with a small attention/cache boundary shared
by dense and paged execution. Reproduce each report at its recorded revision;
the original separate-sign prototype is at `be7fd68`.

The current stepper places all original rows before all sign-flipped rows
for both prefill and continuation. The `split-linear` policy keeps each
request's projection size for each sign. Each series has a separate page
lease per sign. The published timings used separate sign prefills.
Repeat the matched runs below to measure the current executor.

## Execution and ownership

`native_stepping.py` takes exclusive ownership of the runtime's model until close.
Close restores the original attention forwards even when lease cleanup raises.
Run whole forecasts before constructing the paged stepper or after closing it.
The stepper retains the original tokenizer,
transformers/FFNs, weights, heads, outer/cumulative normalization, four-patch
feedback, sign statistics and forecast postprocessing. Attention preserves
**RoPE → Q/K RMS → learned Q scaling**, with backend scale **1.0**.

Whole leading masked **patch tokens** are omitted after original normalization;
raw histories are never trimmed first. This preserves the normalization width
and partially observed patches while mapping valid positions to ordinary causal
attention. Prefill supplies valid context patches; each later 128-point forecast
block supplies four queries. Packed metadata supports different series positions.

`paged_cache.py` creates a fixed physical pool with 16-token pages. Each
`(series, sign)` has its own vLLM lease and disjoint block IDs. Twenty layer views
each have shape `[pages,16 heads,16 patch tokens,160 K/V values]`. Keeping signs
in the same physical view allows one attention call per layer for all normal/
flipped rows. The arena's original two-view mode remains available for backend
tests. Completion/cancellation returns both signs' leases; close drops the pool.
One cohort metadata plan is invalidated on lease changes. All work/page reuse
uses one CUDA stream.

Both dense and paged steppers use one prefill for both signs and share
the same continuation code. Before each block, the stepper passes the
current request sizes to the runtime. Reordering or retiring a request
changes that list for the next call. The paged backend handles metadata,
cache writes and attention. It uses empty dense K/V tensors and the same
counter arithmetic as the control.

Upstream-compatible `DecodeCache` objects hold counters and empty dense K/V.
Their `state.cache_bytes` is therefore **not** the native footprint. Report
`arena.cache_bytes` (fixed pool, including unused/null pages), leased-page bytes,
and actual allocated/reserved/device peaks separately.

## Manual checks

Use the Linux TimesFM environment and an idle GPU; dependency/checkpoint pins
are unchanged. `TRITON_F32_DEFAULT=ieee` must precede Triton import/compilation.
Torch's TF32 flags alone do not specify Triton `tl.dot` input precision.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=4 TRITON_F32_DEFAULT=ieee
export TRITON_CACHE_DIR="$PWD/results/native-kv-triton-ieee"
export VTSFM_RUN_TIMESFM_NATIVE_KV=1 PYTHONPATH=src:tests:.
export VTSFM_TIMESFM_FLIP_LAYOUT=split-linear
.venv-timesfm25/bin/python -m pytest tests/test_timesfm_native_kv.py -q -s \
  --basetemp results/native-kv-checks-NEW
```

Checks cover FP32 causal append, separate signs/requests, release/reuse,
patch/block boundaries, ragged histories, C8192/H1024 and mixed decode positions.
All nine forecast quantiles use unchanged `rtol=atol=1e-4`. These tests remain
manual; the small Modal contract job does not qualify this prototype.

## Matched comparison

Help is CPU-safe. GPU runs require cached weights and, with `--data-dir`, a
previously prepared AssetOpsBench fixture; the harness downloads nothing.

```bash
.venv/bin/python -m benchmarks.timesfm_native_kv --help
.venv-timesfm25/bin/python -m benchmarks.timesfm_native_kv \
  --backend ablation --contexts 512 --horizons 1024 --rows 2 \
  --requests 100 --warmups 5 --repetitions 4 --data-dir data \
  --output results/native-kv-comparison-NEW
```

Each backend/repetition uses a fresh process. Timed calls include initialization,
all forecast blocks, finalization/release and CUDA synchronization. Startup,
input preparation, parity checks, pool creation, GC and pool destruction are
excluded. Results are **sequential in-process forecast latency**, not HTTP or
concurrent scheduling throughput. The fixed pool remains in measured memory;
20 ms NVML samples can miss transients. Raw samples, source/package hashes,
input checksums and failure/cancellation records are retained. Outputs are
parity-checked before timing; not every timed forecast is archived/rescored.

Both experimental harnesses check NVML compute/graphics ownership before and
after each timed forecast or microbatch, outside timing. Foreign activity fails
the point, preserves raw partial samples and invalidates performance summaries.
Snapshots cannot exclude very short activity between checks and do not reserve
the GPU. Arrange an uninterrupted window; exclude interrupted attempts from the
primary comparison and rerun the full counterbalanced set.

`--backend ablation` alternates the optimized dense and paged implementations.
Four repetitions balance their order. This isolates the attention/cache
implementation within shared optimized execution, including its allocation,
lease, metadata, append/gather and prefill costs; it is not a kernel-only result.

`--profile` records one additional warmed forecast after timing. Its Chrome
trace and kernel/copy counts are separate diagnostics. Traced durations do not
replace untraced latency, and profiling allocations do not overwrite timed peaks.

`--control-checkout /path/to/optimized-adapter` adds a fourth, rotated stepper
control. Use a checkout that supports `split-linear` and the same benchmark
file. The harness checks the file hash and runs both checkouts in the same
Python environment. Four repetitions balance all four order positions.
The published control used PR #61. Use its recorded revisions and original
harness to reproduce that earlier experiment.

## Precomputed attention diagnostic

For a narrower comparison, `benchmarks.timesfm_attention_ablation` uses identical
synthetic FP32 Q/K/V with 16 heads of size 80, scale 1 and four causal queries.
The compact SDPA control uses exactly `prefix + 4` contiguous K/V positions.
The optimized dense forecast path uses the full padded cache width. At
C512/H1024, the first decode has 20 valid positions and the dense forecast
passes all 44 cache slots to SDPA with a mask. The paged graph advantage at short
prefixes and the crossover apply to the compact control.

The diagnostic times SDPA and vLLM 2D Triton attention, each with and without
four-slot cache updates.

```bash
.venv-timesfm25/bin/python -m benchmarks.timesfm_attention_ablation \
  --prefixes 16,64,256 --rows 2,4,16 --samples 100 --iterations 50 \
  --warmups 10 --repetitions 4 --output results/attention-eager-NEW
# Repeat with a fresh output directory and --cuda-graphs for fixed-shape replay.
```

Rows are internal attention rows, including signs: four rows correspond to B2.
Metadata, leases, QKV/normalization, neural layers and scheduling are excluded.
The same four slots are rewritten, not appended indefinitely. Both backends
coexist, so this diagnostic makes no independent peak-memory comparison.
CUDA events report stream elapsed time, including possible CPU launch gaps;
wall time also includes the final event synchronization. P95 is across samples
that each average 50 operations, not per-request tail latency.

`--cuda-graphs` captures each fixed operation outside timing, retains static
outputs and checks replay parity. It reduces per-operation Python launch work
but does not measure summed kernel duration or enable graphs for full forecasts/
serving. Eager and graph results must remain separately labeled. All native
Triton results use conservative 2D attention, not tuned split-K scratch.

## Remaining engine work

Current pooling markers describe whole forecasts/forecast blocks, rather than
patch tokens and isolated series/sign streams. They cannot be reused as native
KV attention metadata. A production port needs explicit patch-level scheduling,
model/runner KV registration, series/sign isolation, numerical-state ownership,
completion/assembly, cancellation and admission accounting. The optimized block
executor is shared by both in-process paths; native runner integration and
matched HTTP/load/capacity validation remain separate work. Backend reuse alone
establishes neither engine enablement nor a new kernel.
