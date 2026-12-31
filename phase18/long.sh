set -eo pipefail
source env.sh
exec 9>phase18/cache/long.lock
flock -n 9
seq 0 1 | xargs -P2 -I@ "$SIM" phase18/long.py @
"$ML" phase18/late.py
