set -eo pipefail
source env.sh
exec 9>phase16/cache/band.lock
flock -n 9
timeout 2700 "$ML" phase16/band.py
