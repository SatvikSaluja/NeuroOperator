#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
exec 8>phase6/check-v1/run.lock
flock -n 8 || exit 75
export END_TIME=$(($(date +%s)+1800))
for g in shallow deep duration; do
 timeout 600 "$SIM" phase6/check_data.py phase6/check.json "$g"
done
timeout 420 "$ML" phase6/check_eval.py phase6/check.json
timeout 120 "$ML" phase6/check_probe.py phase6/morph.json
timeout 180 "$ML" phase6/check_curve.py phase6/stress.json
timeout 60 "$ML" phase6/recount.py
timeout 60 "$ML" phase6/check_audit.py
