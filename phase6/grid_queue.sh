#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source phase3/env.sh
export PYTHONPATH="$PWD/phase5:$PYTHONPATH"
d=phase6/grid-v1
exec 9>"$d/run.lock"
flock -n 9 || exit 75
pids=()
for j in 0 1 2;do timeout 3600 "$SIM" phase6/grid.py ref "$j" 3 >"$d/ref$j.log" 2>&1 & pids+=($!); done
timeout 3600 "$ML" phase6/grid.py fast 0 1 >"$d/fast.log" 2>&1 & pids+=($!)
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1; done
exit "$rc"
