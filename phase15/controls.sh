set -eo pipefail
source env.sh
exec 9>phase15/cache/controls.lock
flock -n 9
for n in lv heat hh hnn;do
    until [[ -e phase15/cache/$n-joint-67.policy && -e phase15/cache/$n-2015-0.5-64.npz ]];do sleep 60;done
    "$ML" phase15/controls.py "$n"
done
until [[ -e phase15/raw/hnn-fno-choices.csv && -e phase15/cache/stress1015.npz ]];do sleep 60;done
"$ML" phase15/controls.py stress
