set -eo pipefail
source env.sh
mkdir -p phase13/cache
export SIM_SITE=$("$SIM" -c 'import sys;print(sys.path[-1])')
seq 0 3 | xargs -P4 -I@ env PART=@ "$ML" phase13/inverse.py
"$ML" phase13/inverse.py
