#!/usr/bin/env bash
# Phase A of the A100 W&B round: cross-engine matrix (native FastAPI vs vTSFM whole, plus
# vTSFM continuous for TimesFM) on W1-W4, three rounds, then upload to W&B.
# Usage: benchmarks/wandb_round.sh phase-a [adapter...]    (default: timesfm25 toto2 moirai2)
#        benchmarks/wandb_round.sh upload RESULTS_DIR
# Expects: ~/wandb-round/vTSFM checkout with .venv-<adapter>, data/ fixture, AssetOpsBench clone
# (AOB_ROOT, default ~/vtsfm-prof/AssetOpsBench) and a W&B login in ~/.netrc.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
export PYTHONPATH="$root/src:$root/tests:$root"
aob="${AOB_ROOT:-$HOME/vtsfm-prof/AssetOpsBench}"
chiller="$aob/src/couchdb/scenarios_data/shared/iot/chiller_6.json"
gpu="${GPU:-0}"
results="${RESULTS:-$root/results/wandb-round/$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short=12 HEAD)}"
command="${1:?phase-a or upload}"; shift || true

case "$command" in
  phase-a)
    [[ -f "$chiller" ]] || { echo "Missing Chiller 6 fixture: $chiller" >&2; exit 2; }
    adapters=("$@"); [[ ${#adapters[@]} -gt 0 ]] || adapters=(timesfm25 toto2 moirai2)
    mkdir -p "$results/engine-cases" "$results/logs"
    for adapter in "${adapters[@]}"; do
      python=".venv-$adapter/bin/python"
      [[ -x "$python" ]] || { echo "Missing $python" >&2; exit 2; }
      engines=(fastapi vtsfm-whole)
      workloads=(w1 w2 w3)
      if [[ "$adapter" != toto2 ]]; then workloads+=(w4); fi
      if [[ "$adapter" == timesfm25 ]]; then engines+=(vtsfm-continuous); fi
      echo "== $adapter cases" | tee -a "$results/logs/driver.log"
      "$python" -m benchmarks.engines.workloads --adapter "$adapter" --chiller-file "$chiller" \
        --data-dir "$root/data" --out "$results/engine-cases/$adapter.json" 2>&1 | tee -a "$results/logs/$adapter-cases.log"
      echo "== $adapter run: ${engines[*]} on ${workloads[*]}" | tee -a "$results/logs/driver.log"
      "$python" -m benchmarks.engines.run --adapter "$adapter" --cases "$results/engine-cases/$adapter.json" \
        --output "$results/engine-runs/$adapter" --engines "${engines[@]}" --workloads "${workloads[@]}" \
        --rates 10 20 40 80 --rounds "${ROUNDS:-3}" --requests "${REQUESTS:-100}" --gpu "$gpu" \
        2>&1 | tee -a "$results/logs/$adapter-run.log" || echo "FAILED $adapter" | tee -a "$results/logs/driver.log"
    done
    echo "PHASE-A-DONE $results" | tee -a "$results/logs/driver.log"
    ;;
  upload)
    dir="${1:?results directory}"
    export WANDB_DIR="${WANDB_DIR:-$HOME/wandb-round}"  # keep wandb/ run files out of the checkout
    revision="$(git rev-parse --short=12 HEAD)"
    flags=(); [[ -n "${DRY_RUN:-}" ]] && flags+=(--dry-run)
    .venv-timesfm25/bin/python -m benchmarks.wandb_upload "${flags[@]}" engines "$dir"/engine-runs/* \
      --revision "$revision" --report-json "$dir/engines-report.json"
    ;;
  phase-b) exec benchmarks/wandb_phase_b.sh "$@" ;;
  upload-b)
    dir="${1:?phase B results directory}"
    export WANDB_DIR="${WANDB_DIR:-$HOME/wandb-round}"
    flags=(); [[ -n "${DRY_RUN:-}" ]] && flags+=(--dry-run)
    .venv-timesfm25/bin/python -m benchmarks.wandb_upload "${flags[@]}" phase-b "$dir" --revision "$(git rev-parse --short=12 HEAD)"
    ;;
  *) echo "Unknown command: $command" >&2; exit 2 ;;
esac
