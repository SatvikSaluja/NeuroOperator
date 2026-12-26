set -eo pipefail
source env.sh
export SIM_SITE=$("$SIM" -c 'import sys;print(sys.path[-1])')
"$ML" phase14/sealed.py "$@"
