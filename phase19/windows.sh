set -eo pipefail
source env.sh
exec 9>phase19/cache/windows.lock
flock -n 9
seq 0 1|xargs -P2 -I@ "$ML" phase19/windows.py @
"$ML" phase19/windows.py score
