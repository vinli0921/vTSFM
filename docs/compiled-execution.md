# Compiled forecasts

The experimental `--forecast-execution compile` option uses `torch.compile`
for the TimesFM, Toto and Moirai neural cores.

```bash
./scripts/serve.sh --adapter toto2 --forecast-execution compile
```

Eager remains the default. `VTSFM_FORECAST_EXECUTION` accepts `eager` or `compile`;
an explicit CLI value takes precedence. Restart the worker to change modes.
The option applies to the vTSFM numerical adapters. CLI help, discovery and
dry-runs stay CPU-safe, and vLLM retains its existing `--enforce-eager` setting.

## Execution

Each adapter chooses its core and the calls that must retain native arithmetic.
The shared helper compiles the bound `forward` and uses instance-local
`torch.compiler.disable` boundaries. Modules, parameters, checkpoint keys and
strict weight loading are preserved.

| Adapter | Compiled forward | Native boundaries and the behavior they preserve |
| --- | --- | --- |
| TimesFM | `model.forward` | Keep RMSNorm, activations, rotary embeddings, per-dimension scaling and SDPA eager. Each projection uses the row count of its original request and sign. |
| Toto | `model.transformer.forward` | RMSNorm and the gated FFN preserve upstream normalization, activation, and gating arithmetic. The full attention forward retains upstream tensor layout, KV cache handling, and SDPA backend selection, including the BF16 guard documented under [forecast precision](precision.md). |
| Moirai | `model.encoder.forward` | RMSNorm and FFN activations preserve native rounding. The full grouped-query attention forward retains upstream projection, rotary embedding, mask and bias assembly, and SDPA dispatch. |

Padding, normalization, decoding and quantile recursion use the existing tensor
paths. Moirai resolves static `QueryKeyProjection` shape properties before
tracing. For BF16/FP16 Toto, an instance-local layer forward also retains native
unit-scaled residual addition: compiling that scale/add sequence changes
intermediate rounding. The body follows the pinned upstream implementation;
FP32/TF32 keep the original layer forward. This branch includes the
[precision controls](precision.md) from #57.

An earlier Moirai B16/C2048/H800 experiment failed forecast parity with
broader compilation. The largest absolute error was about 0.00984.
Compiling just the encoder and disabling FP contraction still missed the
existing tolerance. Parity checks exercised the current set of boundaries
together. They did not establish which individual boundaries are necessary.
To test a boundary independently, remove only that boundary in a clean
experiment checkout, run the adapter's compiled integration profile, and keep
the error statistics and compiler logs (`TORCH_LOGS=graph_breaks,recompiles`).
Keep precision, checkpoint, contraction and Inductor settings fixed across
the comparison.

The launcher sets `TRITON_DEFAULT_FP_FUSION=0` before Torch/Triton imports.
Direct runtime users must set it before importing Torch. Compilation uses
`dynamic=False` and `fullgraph=False`. Core compilation disables pattern
matching, prologue fusion and epilogue fusion. TimesFM's wider scopes keep
pattern matching off and let Inductor select prologue and epilogue fusion.
All of these scopes disable Inductor CUDA Graphs. The separate
[TimesFM graph owner](timesfm-graph-serving.md) requires eager execution.

The adapter constructor requests Dynamo per-frame/accumulated recompilation
limits of 64/256. The effective limits can differ once vLLM starts the worker.
The [Toto A100 study](baselines/2026-11-25-toto-whole-compile/README.md) observed
a per-frame limit of 16. TimesFM's decode phases exceeded the default eight
specializations. When a legal
new shape exhausts the cache, normal Dynamo warnings and eager fallback keep it
serviceable; retained compiled entries remain usable. Other compiler/model errors
propagate. No shape bucketing or eviction policy is added. See the pinned
[Torch Dynamo settings](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/_dynamo/config.py)
and [Inductor settings](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/_inductor/config.py).

## Moirai attention and precision

| Attention | Eager FP32 | Eager BF16 / TF32 | Compile FP32 / BF16 / TF32 |
| --- | --- | --- | --- |
| `upstream` | Enabled | Default | Default |
| `univariate` | Default for whole forecasts | Rejected at startup | Rejected at startup |

Whole forecasts use the learned per-head bias and native 5-D SDPA. The
univariate path shares matching masks and reuses rotary lookups within
one encoder call. The previous fused 4-D path changed FP32 rounding on
condenser flow. See the [A100 comparison](moirai-attention.md).

Without a precision setting, the default univariate worker selects FP32.
The CLI sets `NVIDIA_TF32_OVERRIDE=0` for the child process. If you start
the worker directly, unset `NVIDIA_TF32_OVERRIDE` or set it to `0`.
The worker rejects `NVIDIA_TF32_OVERRIDE=1` at startup.

Block scheduling requires upstream attention. The CLI also retains the
upstream default for custom `--forecast-limits` profiles. Set
`VTSFM_MOIRAI_ATTENTION=upstream` to run the original encoder on whole
forecasts.

For `VTSFM_MOIRAI_ATTENTION=univariate`, the launcher and direct runtime select
FP32 when precision is unspecified. The launcher sets `NVIDIA_TF32_OVERRIDE=0`
in the child. Direct runtime callers must use an unset or zero override. Moirai
validates the combination before constructing the model. It then configures
precision, installs any selected attention patch, and applies compilation when
enabled. Both univariate attention and compilation install instance-level
attention forwards, so the unqualified combination fails with a configuration
error before either patch is attempted.

## Validation

### Wider FP32 scopes and native arithmetic

For TimesFM without block scheduling, set `VTSFM_TIMESFM_COMPILE_SCOPE`
and use `--forecast-execution compile --forecast-precision fp32`.

| Scope | What runs under Inductor |
| --- | --- |
| `core` | Model forward with the default fusion restrictions. Also supports block scheduling. |
| `wide` | Model forward with the wider fusion settings. |
| `whole` | Forecast assembly and model forward. Native history and running patch statistics separate the compiled regions. |
| `positioned` | Prefill with fixed cache positions. Later blocks use eager execution. |

The adapter selects the request partition before entering the compiled
region. The `whole` scope keeps the native decoder loop eager because
compiling the running statistics changed Chiller forecasts. The loop calls
the compiled neural forward for every block. Use `positioned-eager` with
`--forecast-execution eager` as the positioned control.

The [earlier A100 study](baselines/2026-11-25-timesfm-compile/README.md)
used different arithmetic boundaries. Its warm HTTP speedups and Chiller
parity failures apply to the implementation measured in that study.

Toto defaults to stride-aware scaling. Eager FP32 passed the tested stress signals and integration cases with this setting. Whole compilation still exceeded tolerance on condenser flow with stride-aware scaling. [Toto A100 follow-up](baselines/2026-11-25-toto-native-layout/README.md)

### Experimental whole-forecast scope for Toto FP32

The default compiled Toto path wraps `model.transformer.forward` and keeps
selected submodules eager. Set `VTSFM_TOTO_COMPILE_SCOPE=whole` with
`--forecast-execution compile --forecast-precision fp32` to compile the common
tensor forecast method instead. Both the single-request and fused execution
paths call it. This scope includes masked input preparation, the native forecast
loop and the owned nine-quantile output. It uses the same bounded static
specialization policy, Inductor options and disabled CUDA Graphs as guarded
compilation. The number of resulting compiler graphs can exceed one.

Run the focused comparison on an idle, pinned Linux GPU with the prepared
AssetOpsBench data directory. Start each arm with a fresh output directory and
reverse the arm and shape orders for a second block. Each run uses an
independent native oracle, one serving slot and a fresh worker. The benchmark
reports startup, first call per shape, compiler counters, warm HTTP p50/p95,
requests/s, allocator peaks and sampled device residency separately.

```bash
.venv-toto2/bin/python -m benchmarks.toto_compile --arm eager --data-dir data --output results/toto72/1-eager
.venv-toto2/bin/python -m benchmarks.toto_compile --arm core --data-dir data --output results/toto72/1-core
.venv-toto2/bin/python -m benchmarks.toto_compile --arm whole --data-dir data --output results/toto72/1-whole
VTSFM_TOTO_FAST_UNIT_SCALING=1 VTSFM_TOTO_COMPILE_SCOPE=whole \
  ./scripts/test-models.sh --adapter toto2 --profile integration --forecast-execution compile --forecast-precision fp32
VTSFM_TOTO_FAST_UNIT_SCALING=1 VTSFM_TOTO_COMPILE_SCOPE=whole \
  ./scripts/test-models.sh --adapter toto2 --profile accuracy --forecast-execution compile --forecast-precision fp32
```

The `benchmarks.toto_compile` commands above default to the legacy
`--toto-unit-scaling 1` setting to reproduce the original comparison. The shims'
source pin and both the neural-core and full-forecast compile targets are
checked through the loopback benchmark RPC before timing. First-use costs
include fresh per-arm Inductor and Triton disk caches. Optional `--shapes`
arguments are ordered `rows,context,horizon` triples. With four clients the
reported throughput includes time queued behind the one serving slot. See the
[A100 measurements and qualification](baselines/2026-11-25-toto-whole-compile/README.md).

### Shared model checks

Use the existing manual profiles on an idle GPU:

```bash
./scripts/test-models.sh --adapter all --forecast-execution compile
./scripts/test-models.sh --adapter all --profile accuracy --forecast-execution compile
```

The native reference and native HTTP comparator stay eager. Artifacts record each
backend's execution mode and the server's contraction setting. Untimed parity
requests allow 900 seconds for a cold compiled shape; timed requests retain their
60-second limit.

Compile integration also runs `tests/test_compiled_forecast_runtime.py`: full
FP32 checkpoints, all nine quantiles, B1/C512/H96 and B16/C2048/H800, changed
values and A/B/changed-B/B/A shape reuse. It checks unchanged inputs, strict
`rtol=atol=1e-4`, and actual compiler activity. This retained-shape check is FP32
regardless of the HTTP profile's selected precision. Tiny official CPU models in
`tests/test_compilation_models.py` additionally check parameter ownership,
checkpoint loading and independent model instances.

At `83637a9`, the combined branch passed the six compiled FP32 Moirai
native-versus-HTTP cases with upstream attention and the retained-shape
check. Four compiled Toto tests passed for compact output storage.

On the pinned Torch 2.14/CUDA 13/vLLM 0.33 A100 stack, prior runs passed six
native-versus-HTTP cases plus the FP32 retained-shape check for all three
adapters. BF16 plus compilation passed six HTTP cases for Toto and Moirai.
These runs predate the merge with #46 and later changes on `main`. TimesFM's
optional block scheduler uses the model forward for prefill and its own
incremental decode path. Whole-forecast results cannot qualify that block path.
Issue #17's streaming latency and historical Chronos acceptance remain open.

The selected adapter's [numerical admission limits](numerical-admission.md)
also apply to compiled and reduced-precision requests. The published Toto and
Moirai peak-memory measurements qualify eager FP32 with upstream attention and
TF32 disabled. Recheck the maximum accepted requests and repeated concurrent
waves before relying on those measurements with compilation or reduced precision.

## Matched performance and profiling

### Batch-one A100 results

A local integration checkout at `f750fdd` ran the same AssetOpsBench MetroPT
request through eager and compiled vTSFM HTTP in both orders. The A100-SXM4-40GB
runs used vLLM 0.33.0 V1, Torch 2.14.0+cu130, FP32 with TF32 disabled, upstream
Moirai attention, one client, 512 context points and a 96-point horizon.
Each run completed 100 requests after ten warmups. Startup and first-request
latency were measured separately. Parity checks were outside the timed samples.

| Adapter | Eager p50 / p95 (ms), repeats 1 and 2 | Compiled p50 / p95 (ms), repeats 1 and 2 | First request (s), eager / compiled |
| --- | --- | --- | --- |
| TimesFM | 59.23 / 60.34, 58.53 / 60.31 | 60.14 / 65.52, 59.76 / 61.03 | 0.38 / 8.66 |
| Toto | 123.38 / 126.08, 125.06 / 127.33 | 110.70 / 113.28, 111.07 / 112.62 | 0.42 / 6.34 |
| Moirai | 41.91 / 43.88, 44.16 / 45.55 | 48.23 / 49.57, 48.67 / 50.32 | 0.37 / 5.77 |

The first compiled worker used a fresh disk cache. Toto's warm median fell
10–11%. TimesFM's was about 2% higher and Moirai's was 10–15% higher.
These results cover whole forecasts on this one workload at `f750fdd`.

Separate in-process Torch profiler traces at `3e3ee1d` used the same
shape and confirmed compiler activity for all three adapters. SDPA itself
accounted for about 4–12% of summed GPU kernel time across the six
adapter and execution combinations. That number covers the SDPA call
and excludes the surrounding attention work.

### Reproduce

On one idle GPU, use the same clean checkout and pinned data for both vTSFM
modes. This compares compiled and eager vTSFM HTTP points at the same precision,
request payload, worker settings and concurrency. The native HTTP path is an
additional control. Run the four passes sequentially and keep separate output
folders:

```bash
export VTSFM_MOIRAI_ATTENTION=upstream TRITON_DEFAULT_FP_FUSION=0
out="results/compile-$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"
compare() {
  ./scripts/test-models.sh --adapter all --profile performance --gpu 0 \
    --forecast-precision fp32 --forecast-execution "$1" --backend-order "$2" \
    --batches 1,4 --contexts 128,512,2048 --horizon 96 --clients 1 \
    --warmups 10 --requests 100 --output "$out/$3"
}
compare eager   native,vtsfm eager-1
compare compile native,vtsfm compile-1
compare compile vtsfm,native compile-2
compare eager   vtsfm,native eager-2
```

From each `performance.json`, compare successful vTSFM points for p50 and p95
HTTP latency, series/s, and sampled GPU residency. Report cold compilation
separately from the warmed samples. Retain failed points, raw samples, software
and checkpoint revisions, and hardware metadata. Repeat the same comparison
with `--adapter toto2 --forecast-precision bf16` or
`--adapter moirai2 --forecast-precision bf16` for a BF16 claim.

Trace the runtime separately so Nsight overhead stays outside the HTTP latency
comparison. On the same idle GPU, set `NSYS`, `AOB_ROOT`, and `HF_HOME` as
in the [Nsight harness guide](../benchmarks/nsight/README.md). For each adapter,
run this trace in both modes with the same context, horizon and warmup count:

```bash
export PYTHONPATH="$PWD/src" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0 VTSFM_PRECISION=fp32 OMP_NUM_THREADS=4
for adapter in timesfm25 toto2 moirai2; do
  py=".venv-$adapter/bin/python"
  for mode in eager compile; do
    trace="$out/$adapter-runtime-$mode"
    VTSFM_FORECAST_EXECUTION="$mode" "$NSYS" profile --trace=cuda,nvtx,osrt \
      --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o "$trace" "$py" benchmarks/nsight/driver.py --model "$adapter" --path runtime \
      --round 1 --warm 10 --n 50 --out "$trace.json"
    "$NSYS" export --type sqlite -o "$trace.sqlite" "$trace.nsys-rep"
    "$py" benchmarks/nsight/analyze.py "$trace.sqlite" > "$trace-analysis.jsonl"
  done
done
```

Compare CUDA launches and GPU busy time per request alongside the untraced HTTP
measurements. Review graph breaks and recompilations in a separate diagnostic run
with `TORCH_LOGS=graph_breaks,recompiles`.
