#!/usr/bin/env bash
# Requires trained long-v2 artifacts and preceding cost records.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
c=phase6/stress.json
d=phase6/stress-v1
exec 9>"$d/run.lock"
flock -n 9 || exit 75
export END_TIME=$(($(date +%s)+5400)) MPLBACKEND=Agg
bash phase6/stress_sim.sh
timeout 1600 "$ML" phase6/stress_model.py "$c" weak mixed jitter rollout direct
timeout 800 "$ML" phase6/stress_eval.py "$c" test,cal,general,l5,size frozen
timeout 800 "$ML" phase6/stress_eval.py "$c" test weak mixed jitter rollout direct
bash phase6/stress_mid.sh
timeout 240 "$SIM" phase6/stress_clock.py "$c" sim
timeout 200 "$ML" phase6/stress_clock.py "$c" ml
for stage in stats cost check;do timeout 200 "$ML" "phase6/stress_$stage.py" "$c";done
