#!/usr/bin/env bash
# Phase B of the A100 W&B round: one directory per optimization group under RESULTS.
# Usage: benchmarks/wandb_phase_b.sh [group...]
# See docs/wandb.md for the group list and the limits of SMOKE=1.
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
data="${DATA_DIR:-$root/data}"
chiller="$data/source/chiller_6.json"
rev="$(git rev-parse HEAD)" || exit 2
results="${RESULTS:-$root/results/wandb-round/phase-b-$(date -u +%Y%m%dT%H%M%SZ)-${rev:0:12}}"
smoke=""
if [[ ${SMOKE:-0} == 1 ]]; then smoke=1; fi
requests="${REQUESTS:-$([[ -n $smoke ]] && echo 10 || echo 100)}"
rounds="${ROUNDS:-$([[ -n $smoke ]] && echo 1 || echo 3)}"
graph_reps="${GRAPH_REPS:-$([[ -n $smoke ]] && echo 1 || echo 4)}"   # 4 balances the four arm positions
flip_calls="${FLIP_CALLS:-$([[ -n $smoke ]] && echo 1 || echo 5)}"
adapters=(timesfm25 toto2 moirai2)
py() { ".venv-$1/bin/python" "${@:2}"; }
# In-process harnesses without a --gpu flag see only the selected device as cuda:0.
on_gpu() {
  local pids
  pids="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" || return 1
  [[ -z "$pids" ]] || { echo "GPU occupied by processes $pids" >&2; return 4; }
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" "$@"
}
mkdir -p "$results/logs"
log="$results/logs/driver.log"
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }
[[ -n "$(git status --porcelain)" ]] && { note "dirty checkout; commit first"; exit 2; }
if [[ -e "$results/revision.txt" && "$(<"$results/revision.txt")" != "$rev" ]]; then
  note "Results belong to another revision. Choose a new RESULTS directory."
  exit 2
fi
echo "$rev" > "$results/revision.txt" || exit 2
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

prep() {
  local d="$results/prep" inputs=(--output "$data" --assetops-signals) a
  mkdir -p "$d"
  if [[ -d "$aob" ]]; then inputs+=(--assetops-checkout "$aob"); fi
  step prep py timesfm25 -m benchmarks.prepare_data "${inputs[@]}" || return
  # The flip and graph checks each require one condenser-water-flow case.
  local signals="$d/accuracy-signals-5w.json"
  step prep py timesfm25 -m benchmarks.model_evaluation prepare \
    --data-dir "$data" --assetops-signals --signal-windows 5 --output "$signals" || return
  for a in timesfm25 toto2; do
    step prep on_gpu ".venv-$a/bin/python" tests/model_integration_support.py --adapter "$a" \
      --cases "$signals" --output "$d/$a-native.json" || return
  done
  for a in "${adapters[@]}"; do
    step prep py "$a" -m benchmarks.engines.workloads --adapter "$a" --chiller-file "$chiller" \
      --data-dir "$data" --out "$d/engine-cases-$a.json"
  done
}

chiller_graph() {
  local group="$1" adapter="$2" harness="$3"
  step "$group" py "$adapter" -m "$harness" --cases "$results/prep/accuracy-signals-5w.json" \
    --archived-native "$results/prep/$adapter-native.json" --output "$results/$group" \
    --requests "$requests" --gpu "$gpu" "${@:4}"
}

timesfm-chiller-graph() {
  chiller_graph timesfm-chiller-graph timesfm25 benchmarks.timesfm_chiller_graph_http --packed-layout split-linear
}
toto-graph() { chiller_graph toto-graph toto2 benchmarks.toto_graph_http; }

cuda-graph-replay() {
  local d="$results/cuda-graph-replay"
  step cuda-graph-replay env VTSFM_RUN_TIMESFM_NATIVE_KV=1 TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=4 \
    .venv-timesfm25/bin/python -m benchmarks.timesfm_graph_http --backend all --requests "$requests" --warmups 5 \
    --repetitions "$graph_reps" --data-dir "$data" --gpu "$gpu" --output "$d"
}

whole-fusion() {  # vTSFM whole forecasting with one slot vs four, same commit, shared native reference.
  local d="$results/whole-fusion"; mkdir -p "$d"
  local rates=(20 80) count="$requests"
  if [[ -n $smoke ]]; then rates=(20); count=100; fi
  for a in "${adapters[@]}"; do
    for slots in 1 4; do
      local ref=(--gpu "$gpu"); [[ $slots == 4 ]] && ref+=(--reference-dir "$d/$a-slots1")
      step whole-fusion env VTSFM_ENGINE_SLOTS=$slots ".venv-$a/bin/python" -m benchmarks.engines.run --adapter "$a" \
        --cases "$results/prep/engine-cases-$a.json" --output "$d/$a-slots$slots" --engines vtsfm-whole \
        --workloads w1 w3 --rates "${rates[@]}" --rounds "$rounds" --requests "$count" "${ref[@]}"
    done
  done
}

toto-unit-scaling() {  # Upstream autograd unit scaling (0) vs fast inference shims, eager HTTP.
  # Arms: 0 (upstream), 1 (legacy shim) and stride-aware (Toto's default).
  local d="$results/toto-unit-scaling"; mkdir -p "$d"
  local arms order
  read -r -a arms <<< "${TOTO_SCALING_ARMS:-0 1 stride-aware}"
  for ((block = 1; block <= rounds; block++)); do
    local k=$(( (block - 1) % ${#arms[@]} ))
    order=("${arms[@]:k}" "${arms[@]:0:k}")
    for s in "${order[@]}"; do
      step toto-unit-scaling py toto2 -m benchmarks.toto_compile --adapter toto2 --arm eager --toto-unit-scaling "$s" \
        --data-dir "$data" --gpu "$gpu" --output "$d/block$block-scaling$s" --requests "$requests" --warmups 5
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
        step compile scripts/test-models.sh --profile performance --data-dir "$data" --adapter "$a" --forecast-execution "$ex" \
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
        local parity=strict
        if [[ $p != fp32 ]]; then parity=record; fi
        step precision env VTSFM_PERF_PARITY="$parity" scripts/test-models.sh --profile performance --data-dir "$data" --adapter "$a" --forecast-precision "$p" \
          --batches 4 --contexts 2048 --clients 1 --horizon 96 --requests "$requests" --warmups 5 \
          --gpu "$gpu" --output "$d/$a-$p-r$r"
      done
    done
  done
}

moirai-fused-attention() {  # Native Moirai forward, upstream attention vs univariate patch.
  local d="$results/moirai-fused-attention"; mkdir -p "$d"
  if [[ -n $smoke ]]; then
    : > "$d/points.jsonl"
    for arm in unpatched patched; do
      step moirai-fused-attention on_gpu bash -c '.venv-moirai2/bin/python -m benchmarks.moirai_attention point "$1" 64 2048 96 3 10 >> "$2"' \
        _ "$arm" "$d/points.jsonl"
    done
    step moirai-fused-attention py moirai2 -c '
import json, sys
with open(sys.argv[1]) as f:
    rows = [json.loads(line) for line in f]
if [(p["arm"], p["status"]) for p in rows] != [("unpatched", "ok"), ("patched", "ok")]:
    sys.exit("Moirai attention smoke failed. Check points.jsonl")
' "$d/points.jsonl"
  else
    step moirai-fused-attention on_gpu .venv-moirai2/bin/python -m benchmarks.moirai_attention grid --output "$d/grid"
    step moirai-fused-attention py moirai2 -c '
import csv, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
if not rows or any(p["status"] not in ("ok", "oom") for p in rows):
    sys.exit("Moirai attention grid failed. Check grid.csv")
' "$d/grid/grid.csv"
    step moirai-fused-attention on_gpu .venv-moirai2/bin/python -m benchmarks.moirai_attention parity --output "$d/parity"
  fi
}

continuous-batching() {
  local d="$results/continuous-batching" a r k
  local modes=(single whole continuous) order flags
  local graph="${BLOCK_GRAPHS:-0}"
  for a in "${adapters[@]}"; do
    flags=(VTSFM_EXPERIMENTAL_TOTO_BLOCKS=0 VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS=0)
    case "$a" in
      toto2) flags[0]=VTSFM_EXPERIMENTAL_TOTO_BLOCKS=1 ;;
      moirai2) flags[1]=VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS=1 ;;
    esac
    for ((r = 1; r <= rounds; r++)); do
      k=$(( (r - 1) % 3 ))
      order=("${modes[@]:k}" "${modes[@]:0:k}")
      step continuous-batching env "${flags[@]}" VTSFM_PRECISION=fp32 VTSFM_FORECAST_EXECUTION=eager \
        VTSFM_PREFILL_GROUP_STEPS=0 VTSFM_MOIRAI_ATTENTION=upstream VTSFM_TOTO_FAST_UNIT_SCALING=stride-aware \
        VTSFM_EXPERIMENTAL_TOTO_BLOCK_GRAPH="$graph" VTSFM_EXPERIMENTAL_MOIRAI_BLOCK_GRAPH="$graph" \
        ".venv-$a/bin/python" -m benchmarks.continuous \
        --adapter "$a" --data-dir "$data" --output "$d/$a/round$r" --gpu "$gpu" \
        --requests "$requests" --warmup-requests 5 --modes "$(IFS=,; echo "${order[*]}")" \
        --scenarios sparse,saturated,bursty --diagnostic-requests 0
    done
  done
}

timesfm-flip-decode() {
  local d="$results/timesfm-flip-decode"; mkdir -p "$d"
  local native="$results/prep/timesfm25-native.json"
  [[ -f $native ]] || { note "FAILED timesfm-flip-decode: missing $native"; failures=$((failures + 1)); return 1; }
  step timesfm-flip-decode on_gpu .venv-timesfm25/bin/python -m benchmarks.timesfm_flip_ablation --archived-native "$native" \
    --output "$d/flip.json" --timed-calls "$flip_calls" --packed-layout split-linear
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

groups=(prep cuda-graph-replay timesfm-chiller-graph toto-graph whole-fusion toto-unit-scaling compile
        precision moirai-fused-attention continuous-batching timesfm-flip-decode anomaly-calibration)
for g in "$@"; do
  [[ " ${groups[*]} " == *" $g "* && "$g" != *" "* ]] || { note "unknown group $g"; exit 2; }
done
if (( $# )); then groups=("$@"); fi
for g in "${groups[@]}"; do
  "$g"
  note "done $g"
done
note "PHASE-B-DONE $results failures=$failures"
(( failures == 0 ))
