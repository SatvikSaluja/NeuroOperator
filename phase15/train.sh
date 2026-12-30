set -eo pipefail
source env.sh
exec 9>phase15/cache/train.lock
flock -n 9
printf '%s\n' hnn lv heat hh | xargs -P4 -I@ "$ML" phase15/models.py @
