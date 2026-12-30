set -eo pipefail
source env.sh
for n in lv heat hh hnn;do
  until [[ $(find phase15/cache -name "policy-$n-*.npz"|wc -l) == 64 ]];do sleep 30;done
  "$ML" phase15/policy.py "$n"
done
