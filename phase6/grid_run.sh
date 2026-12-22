#!/usr/bin/env bash
# Warm-start by file. Use only the committed scientific settings with this run ID.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source phase3/env.sh
export PYTHONPATH="$PWD/phase5:$PYTHONPATH" MPLBACKEND=Agg
d=phase6/grid-v1
exec 7>"$d/full.lock"
flock -n 7 || exit 75
trap 'echo "$(date -u) failed $BASH_COMMAND" >>phase6/grid-v1/failure.log' ERR
if ! test -f phase5/models/swift320.so;then timeout 180 bash phase5/build.sh;fi
bash phase6/grid_queue.sh
bash phase6/grid_learn.sh
timeout 600 "$SIM" phase6/grid_effect.py ref
timeout 200 "$ML" phase6/grid_effect.py fast
timeout 120 "$ML" phase6/grid_linear.py fit
timeout 120 "$ML" phase6/grid_repeat.py
timeout 120 "$ML" phase6/grid_eval.py
timeout 120 "$ML" phase6/grid_linear.py eval
timeout 120 "$ML" phase6/grid_audit.py
timeout 60 "$ML" phase6/grid_view.py
for mode in ref fast;do
  if [[ "$mode" = ref ]];then driver="$SIM";else driver="$ML";fi
  timeout 240 "$driver" phase6/grid_clock.py "$mode"
done
