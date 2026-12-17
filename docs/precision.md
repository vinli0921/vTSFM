# Forecast precision

Precision applies for the worker's lifetime. TimesFM defaults to FP32 with
TF32 disabled. An explicit TF32 request keeps the
[same projection sizes](timesfm-full-graph.md#serving-with-strict-native-parity).
Compare its results with the pinned native model running in TF32.
The FP32 numerical request and result formats and pinned checkpoints are unchanged.

```bash
./scripts/serve.sh --adapter toto2 --forecast-precision bf16
./scripts/serve.sh --adapter moirai2 --forecast-precision bf16
./scripts/serve.sh --adapter timesfm25 --forecast-precision tf32
./scripts/serve.sh --adapter timesfm25 --forecast-precision bf16
```

Modes:

- `fp32`: highest FP32 matmul precision, with TF32 disabled.
- `tf32`: FP32 weights and tensors, with high matmul precision and TF32 enabled.
- `bf16`: BF16 compute weights for TimesFM, Toto and Moirai, without autocast.

The launcher reads `VTSFM_PRECISION`. An explicit `--forecast-precision`
takes precedence. When a serving mode selects a precision, the launcher
sets `NVIDIA_TF32_OVERRIDE` in the child process. If you start the worker
directly, a conflicting override causes a startup error.
Torch's matmul setting is process-global, so use separate workers for different
modes. CLI discovery, help and dry-runs stay CPU-safe.

## TimesFM independent forecasts

Independent eager TimesFM forecasts use [native projection sizes](timesfm-full-graph.md#serving-with-strict-native-parity)
in FP32, TF32 and BF16. The default is FP32 with `NVIDIA_TF32_OVERRIDE=0`.
With `--forecast-precision tf32`, the launcher sets `NVIDIA_TF32_OVERRIDE=1`
and the worker keeps TF32 enabled for both signs. Compare this mode with
native TimesFM running in TF32. The four-slot limit still applies.
TimesFM block scheduling with TF32 still needs separate GPU validation.

Eager whole forecasts can share a model call only if each request matches a
[supported split-linear shape](timesfm-full-graph.md#serving-with-strict-native-parity).
If any request falls outside that table, such as three series at 128 forecast
steps, the worker runs both signs separately for each request in the batch.
The requests share a scheduling step but do not share a model call.

TimesFM BF16 supports independent eager forecasts with the default
`split-linear` layout. This mode packs both signs for qualified shapes and
uses separate calls for other shapes. It excludes cross-request fusion,
block scheduling, compilation, graph replay and fused patch statistics.

The worker and the official TimesFM reference use the same conversion policy.
Linear layers, hidden states and attention use BF16. Normalization, rotary math,
the KV cache and forecast feedback stay in FP32. Each attention call casts
the query and cached keys and values to BF16. Both output heads return FP32
before the decoder reverses normalization. Check parity against the reference
at the same precision. Compare accuracy against observed values separately.

## Toto inference unit scaling

Toto defaults to `stride-aware` unit scaling. It skips multiplication only
for contiguous inputs with a Python scalar scale of `1.0`. It uses the pinned
upstream multiplication for strided inputs and keeps tensor-valued scales on
the device. The setting applies independently of the selected precision.

Set `VTSFM_TOTO_FAST_UNIT_SCALING=0` for the upstream autograd wrappers or `=1`
for the legacy inference shim. The legacy shim skips identity multiplication
on strided inputs too, which can change a subsequent kernel's rounding. The
A100 eager FP32 study reproduced this on the Chiller 6 condenser-flow signal
and found bitwise parity with stride-aware scaling across all five tested
signals and the integration suite. Under the `stride-aware` default, eager
BF16 parity was qualified on the MetroPT B4/C2048/H96 HTTP check (3,456
values); five-signal BF16 parity remains to be re-run. [Toto A100 study](baselines/2026-11-25-toto-native-layout/README.md)

## Native BF16 for Toto and Moirai

Each adapter selects its existing input/output projections, normalization and
rotary modules. A shared conversion helper casts compute weights once, preserving
exact FP32 norm parameters and floating numerical buffers. Instance-local hooks
run normalization and RoPE in FP32, then return BF16 states to the transformer.
Module names and strict checkpoint loading remain unchanged.

Explicit BF16 and TF32 workers use the upstream CPU rotary table construction,
then move the FP32 tables to the model device. This matches the official
checkpoint loaders even when vLLM constructs the model directly on CUDA.
CPU/CUDA sin and cos can differ by one FP32 ulp; a later BF16 rounding can
amplify that difference during recursive forecasting. Configured frequencies
and table lengths are preserved. The default FP32 path is unchanged.

Inputs, scaling and forecast feedback remain FP32. Upstream scalers retain their
own FP64 statistics. The output projection returns FP32 before inverse transforms,
Toto's sinh/sorting/median feedback and Moirai's recursive nine-trajectory
quantile reduction. SDPA retains its native accumulation behavior. Moirai uses
the tensor forecast path from #10; no forecast loop or attention kernel is copied.

Moirai groups unequal histories by their original lengths in FP32, BF16 and
TF32. This matches the native reference. Padding one history can change
CUDA rounding in the other rows. The worker copies only length metadata
to the host and returns forecasts in the original order. Prepared execution
reuses the supplied lengths. The default eager FP32 path makes one model
call per distinct history length. For example, histories of 511 and 512
points need two calls. [Whole-forecast replay](moirai-attention.md#whole-forecast-replay)
supports fixed, mixed and fused modes. Each mode requires complete histories
of the lengths it captures. Other inputs run eagerly.

Moirai BF16 and TF32 require upstream attention. See the
[Moirai settings matrix](compiled-execution.md#moirai-attention-and-precision).

For Toto BF16, singleton variate attention with more than 65,535 flattened
CUDA batches excludes FlashAttention locally, allowing efficient attention and
the upstream math backend. All other calls retain their original selection.
The instance-local wrapper calls the original attention forward and restores
backend flags, including after errors. At B256/C8192/H96 this attention batch is
256 × (256 context patches + 3 forecast patches) = 66,304; the pinned Flash
launcher exceeds its CUDA grid limit. The matching BF16 native reference records
and uses this same explicit backend policy because the original full-shape
kernel fails. The preserved original failure is not a parity pass.

## Manual checks

The existing manual runner forwards precision to both official native inference
and vTSFM HTTP, and records the mode in runtime and performance artifacts:

```bash
./scripts/test-models.sh --adapter timesfm25 --forecast-precision bf16 --profile integration
./scripts/test-models.sh --adapter moirai2 --forecast-precision bf16 --profile integration
./scripts/test-models.sh --adapter toto2 --forecast-precision bf16 --profile accuracy
./scripts/test-models.sh --adapter all --forecast-precision tf32 --profile performance
```

The runner's default remains the existing FP32/TF32-off control. Run FP32 and BF16
accuracy profiles separately and compare observed-label scores; parity against a
matching BF16 native reference does not establish lossless precision. Native and
served models share the dtype conversion policy but execute separate official
forecast paths. CPU tests independently inspect conversion values and boundaries.

On the pinned Torch 2.14/CUDA 13/vLLM 0.33 A100 stack, the six native-versus-HTTP
cases passed for Toto/Moirai BF16 and all three TF32 adapters, including long,
ragged and repeated forecasts. Tiny official CPU/CUDA models additionally check
conversion values, sensitive dtype boundaries, checkpoint keys and instance
isolation.

Separate FP32 and reduced-precision accuracy profiles scored 1,120 observed labels
per model/mode from five correlated AssetOps sensor windows. Mean MAE changed by
+0.1975% for Toto BF16 and +0.0429% for Moirai BF16; MAE/MASE/SQL changes for TF32
were below 0.033% on this slice. These are limited regression checks, not a
lossless-precision or general model-accuracy claim.

A separate synthetic Toto BF16 B256/C8192/H96 check compared all 221,184 values
bitexact against native inference using the documented non-Flash policy. The
original native Flash failure is retained separately. This checks the runtime,
not the HTTP request envelope or concurrent admission limits.

GPU correctness checks used authorized shared capacity. Latency, throughput and
comparative memory remain manual acceptance work for #21. Preserve strict parity
tolerances and compare matching FP32, TF32 and BF16 workloads on an idle GPU.
