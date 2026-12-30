set -eo pipefail
source env.sh
run(){
 if [[ ! -f phase16/$2 ]];then
  if ! systemctl --user is-active --quiet "$1"16;then
    systemd-run --user --collect --unit="$1"16 --working-directory="$PWD" -p Nice=12 -p RuntimeMaxSec=28800 -p MemoryMax=1900M taskset -c 8-11 "$ML" phase16/$1.py
  fi
 fi
}
for j in $(seq 1 6000);do
 [[ ! -e phase16/STOP ]] && (( $(date +%s)<1800316800 )) || exit 75
 if ! grep -qs Discharging /sys/class/power_supply/BAT*/status;then
   if [[ ! -f phase16/cache/start-external ]];then run external jadai.csv; touch phase16/cache/start-external;fi
   if [[ -f phase16/gate.csv && ! -f phase16/cache/start-step ]];then run step step.csv;touch phase16/cache/start-step;fi
   if [[ -f phase16/horizon-double-67.csv && ! -f phase16/horizon.csv ]] && [[ $(find phase16 -name 'horizon-*.csv'|wc -l) == 18 ]];then "$ML" phase16/check.py lv heat hh;fi
   if [[ -f phase16/cache/choices-hnn-383.csv && -f phase16/budget-hnn.csv ]];then
     "$ML" phase16/summary.py hnn
     "$ML" phase16/check.py hnn
     exit
   fi
 else
   rm -f phase16/cache/start-{external,step}
 fi
 sleep 60
done
