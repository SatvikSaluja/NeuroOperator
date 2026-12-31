set -eo pipefail
source env.sh
export PYTHONPATH="phase14/cache/efel:$PYTHONPATH"
g++ -O3 -fPIC -shared phase18/point.cpp -o phase18/cache/point.so
for i in $(seq 1 90);do [[ ! -s phase18/passive_summary.csv ]]||break;sleep 2;done
test -s phase18/passive_summary.csv
"$ML" phase18/features.py passive
"$ML" phase18/active.py
"$ML" phase18/features.py active
