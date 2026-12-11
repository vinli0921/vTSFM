#!/usr/bin/env bash
# Phase A of the A100 W&B round: cross-engine matrix (native FastAPI vs vTSFM whole, plus
# vTSFM continuous for TimesFM) on W1-W4, three rounds, then upload to W&B.
# Usage: benchmarks/wandb_round.sh phase-a [adapter...]    (default: timesfm25 toto2 moirai2)
#        benchmarks/wandb_round.sh upload RESULTS_DIR
# Expects: ~/wandb-round/vTSFM checkout with .venv-<adapter>, data/ fixture, AssetOpsBench clone
# (AOB_ROOT, default ~/vtsfm-prof/AssetOpsBench) and a W&B login in ~/.netrc.
# Upload settings: REVISION (default: the commit recorded in the results' manifests),
# UPLOAD_PYTHON (default .venv-timesfm25/bin/python), WANDB_DIR, DRY_RUN=1.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
export PYTHONPATH="$root/src:$root/tests:$root"
aob="${AOB_ROOT:-$HOME/vtsfm-prof/AssetOpsBench}"
chiller="$aob/src/couchdb/scenarios_data/shared/iot/chiller_6.json"
gpu="${GPU:-0}"
results="${RESULTS:-$root/results/wandb-round/$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short=12 HEAD)}"
command="${1:?phase-a or upload}"; shift || true
upload_python="${UPLOAD_PYTHON:-.venv-timesfm25/bin/python}"

# The measured commit, not the checkout's HEAD at upload time.
recorded_revision() {
  [[ -n "${REVISION:-}" ]] && { echo "$REVISION"; return; }
  "$upload_python" - "$@" <<'PY'
import json, sys
from pathlib import Path
commits = {json.loads(p.read_text())['commit'][:12] for root in sys.argv[1:] for p in Path(root).rglob('manifest.json')
           if 'commit' in json.loads(p.read_text())}
if len(commits) != 1:
    sys.exit(f'Expected one recorded commit, found {sorted(commits)}; set REVISION')
print(commits.pop())
PY
}
upload_env() {
  export WANDB_DIR="${WANDB_DIR:-$HOME/wandb-round}"  # keep wandb/ run files out of the checkout
  mkdir -p "$WANDB_DIR"
}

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
    upload_env
    shopt -s nullglob
    runs=("$dir"/engine-runs/*)
    (( ${#runs[@]} )) || { echo "No engine runs under $dir/engine-runs" >&2; exit 2; }
    revision="$(recorded_revision "${runs[@]}")"
    flags=(); [[ -n "${DRY_RUN:-}" ]] && flags+=(--dry-run)
    "$upload_python" -m benchmarks.wandb_upload "${flags[@]}" engines "${runs[@]}" \
      --revision "$revision" --report-json "$dir/engines-report.json"
    ;;
  phase-b) exec benchmarks/wandb_phase_b.sh "$@" ;;
  upload-b)
    dir="${1:?phase B results directory}"
    upload_env
    if [[ -d "$dir/whole-fusion" ]]; then revision="$(recorded_revision "$dir/whole-fusion")"
    else revision="${REVISION:-$(basename "$dir")}"; revision="${revision##*-}"; fi  # .../phase-b-<time>-<rev12>
    flags=(); [[ -n "${DRY_RUN:-}" ]] && flags+=(--dry-run)
    "$upload_python" -m benchmarks.wandb_upload "${flags[@]}" phase-b "$dir" --revision "$revision"
    ;;
  *) echo "Unknown command: $command" >&2; exit 2 ;;
esac
