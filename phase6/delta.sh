#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/delta-v1
c=phase6/delta.json
exec 7>"$d/run.lock"
flock -n 7 || exit 75
if [[ ! -f phase6/feedback-v3/models/matched-1-67.pt ]];then bash phase6/feedback.sh;fi
for split in train test;do timeout 300 "$SIM" phase6/delta_data.py "$c" "$split";done
timeout 300 "$SIM" phase6/donor_data.py "$c" test
timeout 600 "$ML" phase6/delta_fit.py "$c"
timeout 300 "$ML" phase6/delta_eval.py "$c"
timeout 300 "$SIM" phase6/delta_fine.py "$c"
timeout 180 "$ML" phase6/delta_audit.py "$c"
