set -eo pipefail
source env.sh
exec 9>phase15/cache/train.lock
flock -n 9
until [[ $(find phase15/cache -name "hnn-train[0-9]*.npz"|wc -l) == 512 ]];do sleep 20;done
printf '%s\n' hnn lv heat hh | xargs -P4 -I@ "$ML" phase15/models.py @
