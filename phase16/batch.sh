set -eo pipefail
source env.sh
for n in lv heat hh hnn;do
 until [[ -f phase16/ceiling-$n.csv ]];do sleep 60;done
 "$ML" phase16/"$1".py "$n"
done
