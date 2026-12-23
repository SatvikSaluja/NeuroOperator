#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/scale-v1
c=phase6/scale.json
exec 9>"$d/queue.lock"
flock -n 9 || exit 75
export END_TIME=$(($(date +%s)+5400))
trap 'echo "$(date -u) stopped $BASH_COMMAND" >> phase6/scale-v1/failures.log' ERR
if [[ ${1:-resume} == follow ]];then
  timeout 1600 bash -c 'until [[ -f phase6/scale-v1/data/ring-0127.npz && -f phase6/scale-v1/models/solo384-1-67.pt ]];do test ! -f phase6/STOP || exit 1; sleep 5;done'
else
  for stage in pair ring;do timeout 900 "$SIM" phase6/scale_data.py "$c" "$stage" >>"$d/$stage.log" 2>&1;done
  bash phase6/scale_fit.sh 384
fi
bash phase6/scale_fit.sh 1536
timeout 600 "$ML" phase6/scale_score.py "$c" >"$d/score.log" 2>&1
