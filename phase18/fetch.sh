set -eo pipefail
exec 9>phase18/cache/download.lock
flock -n 9
source env.sh
seq 0 1 | xargs -P2 -I@ "$SIM" phase18/download.py @
