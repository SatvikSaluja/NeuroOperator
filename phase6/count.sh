#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/count-v1
c=phase6/count.json
exec 8>"$d/run.lock"
flock -n 8 || exit 75
export END_TIME=$(($(date +%s)+2100))
if [[ ! -f phase6/feedback-v3/models/donor-1-67.pt ]];then bash phase6/feedback.sh;fi
timeout 500 "$SIM" phase6/donor_data.py "$c" test
timeout 240 "$SIM" phase6/count_data.py "$c"
timeout 360 "$ML" phase6/count_fit.py "$c"
timeout 480 "$ML" phase6/count_score.py "$c"
timeout 360 "$SIM" phase6/timing_data.py "$c"
timeout 180 "$ML" phase6/timing_eval.py "$c"
timeout 240 "$SIM" phase6/delay_data.py "$c"
timeout 180 "$ML" phase6/delay_eval.py "$c"
timeout 240 "$SIM" phase6/delay_grid.py "$c"
timeout 60 "$ML" phase6/delay_plot.py
timeout 300 "$SIM" phase6/refine320.py "$c"
