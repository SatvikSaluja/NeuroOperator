#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/long-v2
c=phase6/long2.json
exec 7>"$d/run.lock"
flock -n 7 || exit 75
export END_TIME=$(($(date +%s)+4200)) MPLBACKEND=Agg
trap 'echo "$(date -u) stopped $BASH_COMMAND" >>phase6/long-v2/failures.log' ERR
echo $$ >"$d/worker.lock"
trap 'rm -f phase6/long-v2/worker.lock' EXIT
timeout 650 "$SIM" phase6/scale_data.py "$c" ring >>"$d/sim.log" 2>&1 &
sim_pid=$!
timeout 3000 "$ML" phase6/long_fit.py "$c" >>"$d/train.log" 2>&1
wait "$sim_pid"
timeout 500 "$ML" phase6/long_score.py "$c" >>"$d/score.log" 2>&1
timeout 150 "$ML" phase6/long_audit.py "$c" >>"$d/audit.log" 2>&1
date -u >"$d/complete.txt"
