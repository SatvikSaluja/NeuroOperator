set -eo pipefail
source env.sh
for n in lv heat hh hnn;do
 case "$1" in
  rank) output=phase16/crossfit-$n.csv ;;
  budget) output=phase16/budget-$n.csv ;;
  design) output=phase16/cache/choices-$n-383.csv ;;
  reliable) output=phase16/risk-$n.csv ;;
  *) exit 64 ;;
 esac
 if [[ -s "$output" ]];then continue;fi
 until [[ -s phase16/ceiling-$n.csv ]];do
   [[ ! -f phase16/STOP ]] && (( $(date +%s)<1800316800 )) || exit 75
   sleep 60
 done
 "$ML" phase16/"$1".py "$n"
done
