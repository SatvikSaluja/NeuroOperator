set -eo pipefail
source env.sh
exec 9>phase18/cache/range.lock
flock -n 9
seq 0 1 | xargs -P2 -I@ "$SIM" phase18/range18.py @
"$ML" phase18/profile18.py
