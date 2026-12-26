set -eo pipefail
source env.sh
mkdir -p phase14/cache
exec 9>phase14/cache/search.lock
flock -n 9
export SIM_SITE=$("$SIM" -c 'import sys;print(sys.path[-1])')
for KIND in outside basket long; do
 export KIND
 seq 0 7 | xargs -P8 -I@ env PART=@ "$ML" phase14/search.py
 "$ML" phase14/search.py
done
