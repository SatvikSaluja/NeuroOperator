#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
if [[ ! -x "$ML" ]]; then ML=python3; fi
out=$(mktemp -d)
"$ML" phase12/check_final.py
"$ML" phase12/table.py "$out"
for ext in md csv; do cmp "$out/CANONICAL_RESULTS.$ext" "CANONICAL_RESULTS.$ext"; done
echo 'Both canonical tables match'
if [[ "${1:-}" == --retrain ]]; then
 export RETRAIN_DIR="${RETRAIN_DIR:-$out/retrain}"
 echo "Training cache $RETRAIN_DIR"
 "$ML" phase12/retrain.py
fi
