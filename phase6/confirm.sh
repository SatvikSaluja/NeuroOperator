#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/stress-v2
c=phase6/confirm.json
exec 7>"$d/run.lock"
flock -n 7 || exit 75
export END_TIME=$(($(date +%s)+3600))
trap 'echo "$(date -u) failed $BASH_COMMAND" >>phase6/stress-v2/failure.log' ERR
if [[ ${1:-resume} == follow ]];then
 timeout 850 bash -c 'until [[ -f phase6/stress-v2/data/train16-0255.npz && -f phase6/stress-v2/data/train16-0254.npz && -f phase6/stress-v2/data/test16-0063.npz ]];do test ! -f phase6/STOP || exit 1;sleep 3;done'
else
 for split in train test;do timeout 1300 "$SIM" phase6/stress_data.py "$c" "$split" 16 0 1;done
fi
for arm in weak mixed;do timeout 1200 "$ML" phase6/stress_model.py "$c" "$arm" >>"$d/$arm.log" 2>&1 & if [[ $arm == weak ]];then a=$!;else b=$!;fi; done
wait "$a"
wait "$b"
timeout 600 "$ML" phase6/stress_eval.py "$c" test frozen weak mixed >>"$d/eval.log" 2>&1
timeout 180 "$ML" phase6/confirm.py "$c"
