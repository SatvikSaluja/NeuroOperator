#!/usr/bin/env bash
set -eo pipefail
source env.sh
exec 9>phase16/cache/watch.lock
flock -n 9
launch(){
  local unit=$1 mask=$2 ram=$3
  shift 3
  if ! systemctl --user is-active --quiet "$unit";then
    systemd-run --user --collect --unit="$unit" --working-directory="$PWD" -p Nice=12 -p MemoryMax="$ram" -p RuntimeMaxSec=360000 taskset -c "$mask" "$@"
  fi
}
for j in $(seq 1 6000);do
 [[ ! -f phase16/STOP ]] && (( $(date +%s)<1800316800 )) || exit 75
 if grep -qs Discharging /sys/class/power_supply/BAT*/status;then sleep 60;continue;fi
 launch node16 12-15 2200M bash phase16/node.sh 0 4
 [[ $(grep -c '"donor":' phase16/sources.json || true) == 64 ]] || launch allen16 8-11 1200M "$SIM" phase16/download.py
 [[ -s phase16/horizon.csv ]] || launch horizon16 8-11 3200M bash phase16/horizon.sh
 [[ -s phase16/gate.csv ]] || launch dad16 8-11 1500M bash phase16/one.sh dad
 [[ -s phase16/crossfit-hnn.csv ]] || launch rank16 8-11 2100M bash phase16/batch.sh rank
 [[ -s phase16/mouse_diff.csv ]] || launch mouse16 8-11 1800M bash phase16/mouse.sh
 [[ -s phase16/ceiling-hnn.csv ]] || launch sync16 8-11 1300M bash phase16/collect.sh
 for m in design reliable budget;do launch ${m}16 8-11 3000M bash phase16/batch.sh "$m";done
 while ! grep -qs Discharging /sys/class/power_supply/BAT*/status;do
    [[ ! -e phase16/STOP && ! -e phase16/rank-hnn.csv ]] || exit
    sleep 60
 done
 sleep 180
done
