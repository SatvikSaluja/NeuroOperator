set -eo pipefail
source env.sh
exec 9>phase15/cache/predict.lock
flock -n 9
for j in $(seq 1 180);do
  if (( $(date +%s) >= 1800316800 )) || [[ -e phase15/STOP ]];then exit 75;fi
  n=$(find phase15/cache -name '*.pt'|wc -l)
  if [[ $n != "$last" ]];then
    for sys in lv heat hh hnn;do "$ML" phase15/predict.py "$sys";done
    last=$n
  fi
  if [[ $n == 72 ]] && [[ $(find phase15/cache -name 'hnn-*-*-*.npz'|wc -l) -ge 84 ]];then
    for sys in lv heat hh hnn;do "$ML" phase15/evaluate.py "$sys";done
    "$ML" phase15/report.py
    exit
  fi
  sleep 120
done
exit 75
