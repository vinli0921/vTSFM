# Record A100 benchmarks in W&B

The [project workspace](https://forge.coreweave.com/wandb/jc6980-columbia-university/vtsfm-a100-final)
contains earlier measurements. Each new round records its own runtime revision.
Keep the raw results. The uploader reads them after timing ends.

## Run a local check

Use an idle Linux A100 with the three [adapter environments](model-integration.md)
and cached checkpoints. Start in a clean checkout. Keep `results/` and `data/`
out of Git. Set `GPU` to the physical GPU index if it is not zero.

```bash
export WANDB_MODE=offline
export VTSFM_WANDB_ENTITY=jc6980-columbia-university
export VTSFM_WANDB_PROJECT=vtsfm-a100-final
export DATA_DIR="$PWD/data"
export RESULTS="$PWD/results/wandb-round/$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
export SMOKE=1

benchmarks/wandb_round.sh phase-b prep
PAYLOAD_FORM=base64 benchmarks/wandb_round.sh phase-a
benchmarks/wandb_round.sh phase-b continuous-batching toto-unit-scaling \
  moirai-fused-attention timesfm-flip-decode toto-graph timesfm-chiller-graph
```

The preparation step verifies the pinned AssetOpsBench files. It downloads
missing files or copies them from `AOB_ROOT` if you supply a checkout.
It creates a five-origin signal manifest and independent FP32 CUDA references
for TimesFM and Toto. Use the same data and results directories for all steps.
Use a new results directory when you change revisions or payload formats.

### Check the records

A dry run needs no W&B package. Use the project CPU environment to check
the reports. To exercise the SDK, install it in a separate environment.
The example keeps the run files on disk and leaves the shared project unchanged.

```bash
DRY_RUN=1 UPLOAD_PYTHON=.venv/bin/python benchmarks/wandb_round.sh upload "$RESULTS"
DRY_RUN=1 UPLOAD_PYTHON=.venv/bin/python benchmarks/wandb_round.sh upload-b "$RESULTS"

uv venv --python .venv/bin/python .venv-wandb
uv pip install --python .venv-wandb/bin/python wandb
export UPLOAD_PYTHON=.venv-wandb/bin/python
export WANDB_DIR="$RESULTS/offline"
export WANDB_MODE=offline
benchmarks/wandb_round.sh upload "$RESULTS"
benchmarks/wandb_round.sh upload-b "$RESULTS"
```

The two upload commands read Phase A and Phase B respectively. The SDK stores
each run under `$WANDB_DIR/wandb/offline-run-*`. With W&B 0.31.3, use
`.venv-wandb/bin/wandb leet inspect --summary --json PATH` to read a run file.
If you omit offline mode, the SDK can publish runs to the configured project.

## Select measurements

Phase A compares direct native inference, FastAPI and vTSFM whole forecasts.
It also tests TimesFM block scheduling and Moirai univariate attention.
The default payload is JSON. Set `PAYLOAD_FORM=base64` for compact HTTP inputs.
Direct calls have no HTTP payload. The default matrix covers W1–W3, plus W4
on TimesFM and Moirai. See [the engine workloads](../benchmarks/engines/README.md).
A smoke run uses W1, one round and 100 requests per engine.

Phase B accepts one or more groups. With no group names it runs all groups,
including preparation and calibration.

| Group | Measurement |
| --- | --- |
| `cuda-graph-replay` | TimesFM dense and paged execution with and without replay |
| `timesfm-chiller-graph` | Split-linear eager, split eager and split graph execution on Chiller 6 |
| `toto-graph` | Toto eager and graph execution on the same Chiller 6 series |
| `whole-fusion` | One slot and four slots on W1 and W3 |
| `toto-unit-scaling` | Upstream wrappers, legacy fast scaling and the stride-aware default |
| `compile` | Eager and compiled serving for each adapter |
| `precision` | FP32, TF32 and supported BF16 cases against native at the same precision |
| `moirai-fused-attention` | Direct univariate attention on synthetic inputs |
| `continuous-batching` | Single, whole and block modes for all three adapters on sparse, saturated and bursty arrivals |
| `timesfm-flip-decode` | Split and split-linear flips with native and vector assembly |
| `anomaly-calibration` | Serial and batched Toto conformal calibration |

Both Chiller 6 probes use [split-linear](timesfm-full-graph.md#serving-with-strict-native-parity)
for the packed decoder. It processes both signs together and runs each linear
projection at the native batch size. The timed input must have five complete
512-point histories, a 96-point horizon and an SM80 GPU. The HTTP checks also
test full split execution on a shorter history and a different horizon.

Use `timesfm_flip_layout` to distinguish these records from older `packed`
measurements. To reproduce the original control, run either TimesFM probe
directly with `--packed-layout packed`. Keep any parity failures in the report.

Toto and Moirai block modes are experimental. The driver enables each only
for that adapter's continuous run. For a separate run with block graphs,
set `BLOCK_GRAPHS=1` and select `continuous-batching` in a new results directory.
The `block_graph_requested` setting records the launch option. It cannot tell
you how many batches used a graph. The first mode supplies the reference.
Later modes compare four untimed cases to that reference. The timed requests
measure serving performance. They do not score accuracy.

For calibration, install the recipes extra in the Toto environment and set
`CAL_AOB_ROOT` to a [patched AssetOpsBench checkout](calibration-batching.md).
Smoke mode still runs the full calibration recipe if you select it.

## Interpret the records

- Use the measured commit, adapter, payload, request shape, concurrency and
  timing boundary to match runs. Older directories may require `REVISION`.
- Each point has a group, a job type and a parity tag. The comparison uses
  the harness result. For forecasts, `atol=rtol=1e-4`. A reference or an
  unchecked point carries `parity-unchecked`. An absolute error alone cannot
  determine whether a relative tolerance passed.
- The precision probe records numerical misses for reduced precision.
  It still rejects invalid shapes, identities and nonfinite values.
- A ratio table includes eligible matched pairs only. A smoke check tests
  execution and logging. For primary comparisons, unset `SMOKE`, use at least
  three rounds of 100 timed requests per configuration and rotate the order.
  The Chiller graph probes run two opposite orders. Treat them as diagnostics.
- The Chiller graph counters include warmups. The TimesFM dense and paged
  replay counters cover timed requests only. Sampled GPU residency and
  allocator peaks are separate metrics.
