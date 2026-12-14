#!/usr/bin/env bash
# Measure the cross-engine matrix (phase-a) or individual optimizations (phase-b).
# The separate upload and upload-b commands support DRY_RUN=1 and WANDB_MODE=offline.
# See docs/wandb.md for fixtures, settings and smoke tests.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
export PYTHONPATH="$root/src:$root/tests:$root"
data="${DATA_DIR:-$root/data}"
gpu="${GPU:-0}"
command="${1:?phase-a, phase-b, upload or upload-b}"
shift
upload_python="${UPLOAD_PYTHON:-.venv-timesfm25/bin/python}"

recorded_revision() {
  "$upload_python" - "$@" <<'PY'
import json, os, sys
from pathlib import Path

root = Path(sys.argv[1])
commits = set()
marker = root / 'revision.txt'
if marker.is_file():
    commits.add(marker.read_text().strip())
for path in root.rglob('manifest.json'):
    doc = json.loads(path.read_bytes())
    if commit := doc.get('commit') or doc.get('source_commit'):
        commits.add(commit)
requested = os.environ.get('REVISION')
if requested:
    commits.add(requested)
if not commits and root.name.startswith('phase-b-'):
    commits.add(root.name.rsplit('-', 1)[-1])
full = max(commits, key=len, default='')
if not full or not all(full.startswith(s) and len(s) >= 7 for s in commits):
    sys.exit(f'Expected one measured commit under {root}, found {sorted(commits)}. Check REVISION.')
print(full)
PY
}

case "$command" in
  phase-a)
    results="${RESULTS:-$root/results/wandb-round/$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short=12 HEAD)}"
    adapters=("$@")
    (( ${#adapters[@]} )) || adapters=(timesfm25 toto2 moirai2)
    mkdir -p "$results/engine-cases" "$results/logs"
    chiller="$data/source/chiller_6.json"
    if [[ ! -f "$chiller" ]]; then
      chiller="${AOB_ROOT:-$HOME/vtsfm-prof/AssetOpsBench}/src/couchdb/scenarios_data/shared/iot/chiller_6.json"
    fi
    [[ -f "$chiller" ]] || { echo "Prepare the Chiller 6 fixture or set AOB_ROOT" >&2; exit 2; }
    for adapter in "${adapters[@]}"; do
      python=".venv-$adapter/bin/python"
      [[ -x "$python" ]] || { echo "Missing $python" >&2; exit 2; }
      engines=(fastapi vtsfm-whole)
      workloads=(w1 w2 w3)
      rounds="${ROUNDS:-3}"
      if [[ "$adapter" != toto2 ]]; then workloads+=(w4); fi
      if [[ "$adapter" == timesfm25 ]]; then engines+=(vtsfm-continuous); fi
      if [[ "$adapter" == moirai2 ]]; then engines+=(vtsfm-moirai-univariate); fi
      # The engine report requires 100 requests even for a single repeat.
      if [[ ${SMOKE:-0} == 1 ]]; then workloads=(w1); rounds=1; fi
      "$python" -m benchmarks.engines.workloads --adapter "$adapter" --chiller-file "$chiller" \
        --data-dir "$data" --out "$results/engine-cases/$adapter.json" 2>&1 | tee -a "$results/logs/$adapter-cases.log"
      echo "== $adapter run: ${engines[*]} on ${workloads[*]}" | tee -a "$results/logs/driver.log"
      "$python" -m benchmarks.engines.run --adapter "$adapter" --cases "$results/engine-cases/$adapter.json" \
        --output "$results/engine-runs/$adapter" --engines "${engines[@]}" --workloads "${workloads[@]}" \
        --rates 10 20 40 80 --rounds "$rounds" --requests "${REQUESTS:-100}" --gpu "$gpu" \
        --payload-form "${PAYLOAD_FORM:-json}" 2>&1 | tee -a "$results/logs/$adapter-run.log"
    done
    echo "PHASE-A-DONE $results" | tee -a "$results/logs/driver.log"
    ;;
  phase-b) exec benchmarks/wandb_phase_b.sh "$@" ;;
  upload|upload-b)
    dir="${1:?results directory}"
    [[ -d "$dir" ]] || { echo "No results directory $dir" >&2; exit 2; }
    export WANDB_DIR="${WANDB_DIR:-$root/results/wandb-round}"
    mkdir -p "$WANDB_DIR"
    flags=()
    if [[ ${DRY_RUN:-0} == 1 ]]; then flags+=(--dry-run); fi
    if [[ $command == upload ]]; then
      shopt -s nullglob
      runs=("$dir"/engine-runs/*)
      (( ${#runs[@]} )) || { echo "No engine runs under $dir/engine-runs" >&2; exit 2; }
      revision="$(recorded_revision "$dir/engine-runs")"
      "$upload_python" -m benchmarks.wandb_upload "${flags[@]}" engines "${runs[@]}" \
        --revision "$revision" --report-json "$dir/engines-report.json"
    else
      revision="$(recorded_revision "$dir")"
      "$upload_python" -m benchmarks.wandb_upload "${flags[@]}" phase-b "$dir" --revision "$revision"
    fi
    ;;
  *) echo "Unknown command: $command" >&2; exit 2 ;;
esac
