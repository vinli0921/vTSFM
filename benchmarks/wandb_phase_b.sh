#!/usr/bin/env bash
# Phase B of the A100 W&B round: one directory per optimization group under RESULTS.
# Usage: benchmarks/wandb_phase_b.sh [group...]
#   groups (default, in order): prep cuda-graph-replay whole-fusion toto-unit-scaling compile precision
#                               moirai-fused-attention continuous-batching timesfm-flip-decode
# SMOKE=1 shrinks every group (10 requests, one round/repetition, one Moirai point per arm).
# Expects the same checkout layout as wandb_round.sh plus HF_HOME holding the pinned checkpoints.
# A group that trips the foreign-GPU guard stops the whole phase (exit 4); other failures are
# logged as "FAILED <group>", the next group runs, and the phase exits 1 at the end.
# Environment: GPU (index, default 0), AOB_ROOT (AssetOpsBench checkout), CAL_AOB_ROOT (the
# conformal-patched checkout for anomaly-calibration, default AOB_ROOT), TOTO_SCALING_ARMS.
set -uo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
export PYTHONPATH="$root/src:$root/tests:$root" HF_HUB_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0 TRITON_DEFAULT_FP_FUSION=0
aob="${AOB_ROOT:-$HOME/vtsfm-prof/AssetOpsBench}"
gpu="${GPU:-0}"
chiller="$aob/src/couchdb/scenarios_data/shared/iot/chiller_6.json"
rev="$(git rev-parse --short=12 HEAD)"
results="${RESULTS:-$root/results/wandb-round/phase-b-$(date -u +%Y%m%dT%H%M%SZ)-$rev}"
smoke="${SMOKE:-}"
requests="${REQUESTS:-$([[ -n $smoke ]] && echo 10 || echo 100)}"
rounds="${ROUNDS:-$([[ -n $smoke ]] && echo 1 || echo 3)}"
graph_reps="${GRAPH_REPS:-$([[ -n $smoke ]] && echo 1 || echo 4)}"   # 4 balances the four arm positions
flip_calls="${FLIP_CALLS:-$([[ -n $smoke ]] && echo 1 || echo 5)}"
adapters=(timesfm25 toto2 moirai2)
py() { ".venv-$1/bin/python" "${@:2}"; }
# In-process harnesses without a --gpu flag see only the selected device as cuda:0.
on_gpu() { env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" "$@"; }
mkdir -p "$results/logs"
log="$results/logs/driver.log"
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }
[[ -n "$(git status --porcelain)" ]] && { note "dirty checkout; commit first"; exit 2; }
note "phase-b rev=$rev results=$results requests=$requests rounds=$rounds smoke=${smoke:-0}"

failures=0
# Each step appends to logs/<group>.log. Only this step's output is checked for the foreign-GPU
# guard, so an aborted earlier attempt in the same directory does not stop a clean rerun.
step() {
  local group="$1"; shift
  note "== $group: $*"
  local out; out="$(mktemp)"
  "$@" > "$out" 2>&1
  local status=$?
  cat "$out" >> "$results/logs/$group.log"
  if grep -qE 'Foreign GPU processes|occupied by processes' "$out"; then
    rm -f "$out"; note "FAILED $group (foreign GPU process); stopping phase B"; exit 4
  fi
  rm -f "$out"
  if (( status != 0 )); then
    note "FAILED $group step exit $status: $*"; failures=$((failures + 1)); return "$status"
  fi
}

prep() {  # Signal fixture, five-signal case manifest and the TimesFM native archive for the flip ablation.
  local d="$results/prep"; mkdir -p "$d"
  [[ -f data/model-integration/data_manifest.json ]] || step prep py timesfm25 -m benchmarks.prepare_data \
    --output data/model-integration --assetops-signals --assetops-checkout "$aob"
  # The flip ablation expects one case per signal: keep the five-origin manifest explicitly, in
  # this run's own directory, since main now defaults to non-overlapping windows (#97).
  local signals="$d/accuracy-signals-5w.json"
  [[ -f $signals ]] || step prep py timesfm25 -m benchmarks.model_evaluation prepare \
    --data-dir data/model-integration --assetops-signals --signal-windows 5 --output "$signals"
  # Only native.json is needed here. The chiller condenser_water_flow case misses parity by design
  # (documented in docs/baselines/2026-11-25-timesfm-compile), so pytest's exit 1 is expected.
  scripts/test-models.sh --adapter timesfm25 --profile accuracy --cases "$signals" \
    --data-dir data/model-integration --gpu "$gpu" --output "$d/timesfm25-accuracy" >> "$results/logs/prep.log" 2>&1
  if [[ -f $d/timesfm25-accuracy/timesfm25/native.json ]]; then note "prep: TimesFM native archive ready"
  else note "FAILED prep: no TimesFM native archive"; failures=$((failures + 1)); fi
  for a in "${adapters[@]}"; do
    step prep py "$a" -m benchmarks.engines.workloads --adapter "$a" --chiller-file "$chiller" \
      --data-dir "$root/data" --out "$d/engine-cases-$a.json"
  done
}

cuda-graph-replay() {
  local d="$results/cuda-graph-replay"
  step cuda-graph-replay env VTSFM_RUN_TIMESFM_NATIVE_KV=1 TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=4 \
    .venv-timesfm25/bin/python -m benchmarks.timesfm_graph_http --backend all --requests "$requests" --warmups 5 \
    --repetitions "$graph_reps" --data-dir data --gpu "$gpu" --output "$d"
}

whole-fusion() {  # vTSFM whole forecasting with one slot vs four, same commit, shared native reference.
  local d="$results/whole-fusion"; mkdir -p "$d"
  local rates=(20 80); [[ -n $smoke ]] && rates=(20)
  for a in "${adapters[@]}"; do
    for slots in 1 4; do
      local ref=(); [[ $slots == 4 ]] && ref=(--reference-dir "$d/$a-slots1")
      step whole-fusion env VTSFM_ENGINE_SLOTS=$slots ".venv-$a/bin/python" -m benchmarks.engines.run --adapter "$a" \
        --cases "$results/prep/engine-cases-$a.json" --output "$d/$a-slots$slots" --engines vtsfm-whole \
        --workloads w1 w3 --rates "${rates[@]}" --rounds "$rounds" --requests "$requests" --gpu "$gpu" "${ref[@]}"
    done
  done
}

toto-unit-scaling() {  # Upstream autograd unit scaling (0) vs fast inference shims, eager HTTP.
  # Arms: 0 (upstream), 1 (legacy shim) and stride-aware (Toto's default once #124 lands).
  local d="$results/toto-unit-scaling"; mkdir -p "$d"
  local arms order
  read -r -a arms <<< "${TOTO_SCALING_ARMS:-0 1 stride-aware}"
  for ((block = 1; block <= rounds; block++)); do
    order=("${arms[@]}"); (( block % 2 )) || order=($(printf '%s\n' "${arms[@]}" | tac))
    for s in "${order[@]}"; do
      step toto-unit-scaling py toto2 -m benchmarks.toto_compile --adapter toto2 --arm eager --toto-unit-scaling "$s" \
        --data-dir data --gpu "$gpu" --output "$d/block$block-scaling$s" --requests "$requests" --warmups 5
    done
  done
}

compile() {  # Eager vs compiled forecasting, B1/C512/H96, one client, per adapter.
  local d="$results/compile"; mkdir -p "$d"
  local order
  for ((r = 1; r <= rounds; r++)); do
    (( r % 2 )) && order=(eager compile) || order=(compile eager)
    for a in "${adapters[@]}"; do
      for ex in "${order[@]}"; do
        step compile scripts/test-models.sh --profile performance --adapter "$a" --forecast-execution "$ex" \
          --batches 1 --contexts 512 --clients 1 --horizon 96 --requests "$requests" --warmups 5 \
          --gpu "$gpu" --output "$d/$a-$ex-r$r"
      done
    done
  done
}

precision() {  # FP32 vs TF32 (all) vs BF16 (Toto, Moirai), B4/C2048/H96, one client.
  local d="$results/precision"; mkdir -p "$d"
  for ((r = 1; r <= rounds; r++)); do
    for a in "${adapters[@]}"; do
      local precisions=(fp32 tf32); [[ $a != timesfm25 ]] && precisions+=(bf16)
      (( r % 2 )) || precisions=($(printf '%s\n' "${precisions[@]}" | tac))
      for p in "${precisions[@]}"; do
        step precision env VTSFM_PERF_PARITY=record scripts/test-models.sh --profile performance --adapter "$a" --forecast-precision "$p" \
          --batches 4 --contexts 2048 --clients 1 --horizon 96 --requests "$requests" --warmups 5 \
          --gpu "$gpu" --output "$d/$a-$p-r$r"
      done
    done
  done
}

moirai-fused-attention() {  # Native Moirai forward, upstream attention vs univariate patch.
  local d="$results/moirai-fused-attention"; mkdir -p "$d"
  if [[ -n $smoke ]]; then
    for arm in unpatched patched; do
      step moirai-fused-attention on_gpu bash -c '.venv-moirai2/bin/python -m benchmarks.moirai_attention point "$1" 64 2048 96 3 10 >> "$2"' \
        _ "$arm" "$d/points.jsonl"
    done
  else
    step moirai-fused-attention on_gpu .venv-moirai2/bin/python -m benchmarks.moirai_attention grid --output "$d/grid"
    step moirai-fused-attention on_gpu .venv-moirai2/bin/python -m benchmarks.moirai_attention parity --output "$d/parity"
  fi
}

continuous-batching() {  # single (1 slot), whole (4 slots) and block-continuous serving, offered-arrival replay.
  local d="$results/continuous-batching"; mkdir -p "$d"
  local modes=(single whole continuous) order
  for ((r = 1; r <= rounds; r++)); do
    local k=$(( (r - 1) % 3 )); order=("${modes[@]:k}" "${modes[@]:0:k}")
    step continuous-batching py timesfm25 -m benchmarks.continuous --data-dir data --output "$d/round$r" \
      --gpu "$gpu" --requests "$requests" --warmup-requests 5 --modes "$(IFS=,; echo "${order[*]}")" \
      --scenarios sparse,saturated,bursty --diagnostic-requests 0
  done
}

timesfm-flip-decode() {
  local d="$results/timesfm-flip-decode"; mkdir -p "$d"
  local native="$results/prep/timesfm25-accuracy/timesfm25/native.json"
  [[ -f $native ]] || { note "FAILED timesfm-flip-decode: missing $native"; return; }
  step timesfm-flip-decode on_gpu .venv-timesfm25/bin/python -m benchmarks.timesfm_flip_ablation --archived-native "$native" \
    --output "$d/flip.json" --timed-calls "$flip_calls"
}

anomaly-calibration() {  # Toto conformal recipe, serial sktime calibration vs batched (one fresh process per arm).
  local d="$results/anomaly-calibration"; mkdir -p "$d"
  local cal_root="${CAL_AOB_ROOT:-$aob}"  # must carry the conformal-factory patch (see wandb_calibration)
  for arm in batched serial; do  # the documented order: batched first, then native/serial
    step anomaly-calibration on_gpu env VTSFM_ASSETOPS_ROOT="$cal_root" .venv-toto2/bin/python -m benchmarks.wandb_calibration \
      run --arm "$arm" --gpu "$gpu" --output "$d"
  done
  step anomaly-calibration .venv-toto2/bin/python -m benchmarks.wandb_calibration compare "$d"
}

groups=("$@"); [[ ${#groups[@]} -gt 0 ]] || groups=(prep cuda-graph-replay whole-fusion toto-unit-scaling compile
                                                       precision moirai-fused-attention continuous-batching timesfm-flip-decode
                                                       anomaly-calibration)
for g in "${groups[@]}"; do
  declare -F "$g" > /dev/null || { note "unknown group $g"; exit 2; }
  "$g"
  note "done $g"
done
note "PHASE-B-DONE $results failures=$failures"
(( failures == 0 ))
