set -eo pipefail
source env.sh
for n in lv heat hh hnn;do
  until [[ $(find phase15/cache -name "pred-$n-fno-*.npz"|wc -l) == 252 && -e phase15/cache/$n-2015-0.5-64.npz && -e phase15/cache/$n-joint-67.policy ]];do sleep 60;done
  if [[ ! -f phase15/adapt-$n-diff.csv ]];then "$ML" phase15/adapt.py "$n";fi
done
