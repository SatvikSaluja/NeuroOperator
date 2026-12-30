set -eo pipefail
source env.sh
mkdir -p phase17/cache
exec 9>phase17/cache/lock
flock -n 9
"$SIM" phase17/test.py
seq 0 1|xargs -P2 -I@ "$SIM" phase17/pilot.py @ "$1" 2
