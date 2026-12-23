#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/scale-v1
exec 7>"$d/reliability.lock"
flock -n 7 || exit 75
timeout 3200 bash -c 'until [[ -f phase6/scale-v1/paired.csv && -f phase6/scale-v1/data/shift-0127.npz ]];do test ! -f phase6/STOP || exit 1; sleep 5;done'
timeout 480 "$ML" phase6/reliability.py phase6/scale.json >"$d/reliability.log" 2>&1
