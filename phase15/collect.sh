set -eo pipefail
source env.sh
exec 9>phase15/cache/collect.lock
flock -n 9
for j in $(seq 1 600); do
  if (( $(date +%s) >= 1800316800 )) || [[ -e phase15/STOP ]];then exit 75;fi
  timeout 180 bash phase15/remote.sh pull || echo 'Partial sync, retry next cycle'
  "$SIM" phase15/weak.py
  n=$(find phase15/cache/jac -name '*.npz'|wc -l)
  echo "$n / 1752"
  if [[ $n == 1752 ]];then exit;fi
  sleep 600
done
exit 75
