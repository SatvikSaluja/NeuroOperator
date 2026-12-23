#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/wiring-v1
c=phase6/wiring.json
export MPLBACKEND=Agg END_TIME=$(($(date +%s)+2400))
exec 7>"$d/run.lock"
flock -n 7 || exit 75
for stage in 0 1;do timeout 600 "$SIM" phase6/wiring_data.py "$c" "$stage";done
for updates in 9216 2304;do timeout 500 "$ML" phase6/wiring_score.py "$c" "$updates";done
timeout 120 "$ML" phase6/wiring_eval.py "$c"
timeout 120 "$ML" phase6/wiring_audit.py "$c"
timeout 120 "$ML" phase6/offsets.py "$c"
