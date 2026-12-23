#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
export MPLBACKEND=Agg END_TIME=$(($(date +%s)+1800))
c=phase6/feedback.json
exec 7>phase6/feedback-v3/run.lock
flock -n 7 || exit 75
if ! test -f phase6/cells-v1/models/1-gru-67-24-512-all.pt;then bash phase6/run.sh;fi
for split in pair test shuffle;do timeout 300 "$SIM" phase6/feedback_data.py "$c" "$split";done
for seed in 11 29 67;do timeout 240 "$ML" phase6/feedback_train.py "$c" "$seed";done
timeout 180 "$ML" phase6/feedback_score.py "$c"
for split in train test;do timeout 240 "$SIM" phase6/donor_data.py "$c" "$split";done
for seed in 11 29 67;do timeout 180 "$ML" phase6/feedback_train.py "$c" "$seed" donor;done
timeout 180 "$ML" phase6/feedback_score.py "$c" donor
timeout 120 "$ML" phase6/feedback_verify.py "$c"
