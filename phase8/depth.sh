#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH="${H5PY_PATH:-}:$PYTHONPATH"
export END_TIME=$(date -ud '2026-12-29 20:00 UTC' +%s)
exec 8>phase8/cache/depth.lock
flock -n 8 || exit 75
batch(){
 local jobs=() rc=0
 for i in 0 1 2; do
 timeout 900 "$1" "phase8/$2.py" phase8/design.json "$i" &
 jobs+=($!)
 done
 for j in "${jobs[@]}"; do wait "$j" || rc=$?; done
 return "$rc"
}
batch "$SIM" depth_sim
if [[ ${1:-} == sim ]]; then exit; fi
batch "$ML" depth
timeout 300 "$ML" phase8/depth.py phase8/design.json score
