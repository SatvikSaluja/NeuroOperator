set -eo pipefail
source env.sh
exec 9>phase16/cache/amend.lock
flock -n 9
declare -A attempts
start_once(){
 local unit=$1 script=$2
 if ! systemctl --user is-active --quiet "$unit";then
    if (( ${attempts[$unit]:-0} >= 3 ));then echo "Retry cap for $unit";return;fi
    attempts[$unit]=$((${attempts[$unit]:-0}+1))
    systemd-run --user --collect --unit="$unit" --working-directory="$PWD" -p Nice=14 -p RuntimeMaxSec=36000 -p MemoryMax=2400M taskset -c 8-11 bash "$script"
 fi
}
for j in $(seq 1 6000);do
 [[ ! -e phase16/STOP ]] && (( $(date +%s)<1800316800 )) || exit 75
 if grep -qs Discharging /sys/class/power_supply/BAT*/status;then sleep 60;continue;fi
 if [[ ! -s phase16/feedback_vs_fixed.csv ]];then start_once feedback16 phase16/feedback.sh;fi
 if [[ ! -s phase16/reserve_diff.csv ]];then start_once reserve16 phase16/reserve.sh;fi
 if [[ ! -s phase16/continuous.csv ]];then start_once continuous16 phase16/continuous.sh;fi
 if [[ -s phase16/ceiling-hnn.csv && -s phase16/masked_diff.csv && -s phase16/continuous.csv && ! -s phase16/closed_diff.csv ]];then start_once closed16 phase16/closed.sh;fi
 if [[ -s phase16/continuous.csv && ! -s phase16/band_diff.csv ]];then start_once band16 phase16/band.sh;fi
 if [[ ! -s phase16/cert_diff-hh.csv || ( -s phase16/ceiling-hnn.csv && ! -s phase16/cert_diff-hnn.csv ) ]];then start_once cert16 phase16/cert.sh;fi
 if [[ ! -s phase16/masked_diff.csv ]];then start_once masked16 phase16/masked.sh;fi
 if [[ ! -s phase16/verify-hh.csv ]] || ! grep -q ',mean,' phase16/verify-hh.csv;then start_once correct16 phase16/correct.sh;fi
 if [[ -s phase16/feedback_vs_fixed.csv && ! -s phase16/feedback_audit.csv ]];then "$ML" phase16/audit16.py;fi
 if [[ -s phase16/band_diff.csv && -s phase16/cert_diff-hnn.csv && -s phase16/closed_diff.csv && -s phase16/reserve_diff.csv && -s phase16/continuous.csv && -s phase16/crossfit-hnn.csv && -s phase16/verify-hnn.csv && -s phase16/paired-hnn.csv && -s phase16/masked_diff.csv && -s phase16/mouse_diff.csv && -s phase16/feedback_audit.csv ]];then "$ML" phase16/audit16.py;exit;fi
 sleep 90
done
