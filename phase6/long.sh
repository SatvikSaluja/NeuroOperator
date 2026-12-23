#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/long-v1
c=phase6/long.json
exec 7>"$d/run.lock"
flock -n 7 || exit 75
trap 'echo "$(date -u) failed $BASH_COMMAND" >>phase6/long-v1/failures.log' ERR
if [[ ${1:-resume} == follow ]];then
 timeout 1550 bash -c 'until [[ -f phase6/long-v1/models/1-67-2304.pt && -f phase6/long-v1/data/ring-0255.npz ]];do test ! -f phase6/STOP || exit 1;sleep 5;done'
else
 timeout 700 "$SIM" phase6/scale_data.py "$c" ring >>"$d/sim.log" 2>&1
 timeout 1500 "$ML" phase6/long_fit.py "$c" >>"$d/train.log" 2>&1
fi
timeout 500 "$ML" phase6/long_score.py "$c" >"$d/score.log" 2>&1
timeout 180 "$ML" phase6/long_audit.py "$c"
