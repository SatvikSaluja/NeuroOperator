set -eo pipefail
source env.sh
exec 9>phase16/cache/continuous.lock
flock -n 9
"$SIM" -c 'import sys;sys.path.insert(0,"phase16");from continuous import generate_traces;generate_traces()'
"$ML" phase16/continuous.py
