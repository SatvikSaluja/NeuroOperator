set -eo pipefail
source env.sh
exec 9>phase15/cache/final.lock
flock -n 9
for j in $(seq 1 500); do
  if (( $(date +%s) >= 1800316800 )) || [[ -e phase15/STOP ]];then exit 75;fi
  for sys in heat lv hh hnn;do
    [[ -e phase15/raw/$sys-ode-choices.csv ]] && continue
    [[ $(find phase15/cache -name "pred-$sys-*.npz"|wc -l) == 1512 ]] || continue
    [[ $(find phase15/cache -name "$sys-*.policy"|wc -l) == 6 ]] || continue
    [[ $(find phase15/cache -name "$sys-*-*-*.npz"|wc -l) == 84 ]] || continue
    "$ML" phase15/evaluate.py "$sys"
  done
  if [[ $(find phase15/raw -name '*-choices.csv'|wc -l) == 24 ]];then
    "$ML" phase15/report.py
    exit
  fi
  sleep 90
done
exit 75
