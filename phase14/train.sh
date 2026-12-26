set -eo pipefail
source env.sh
mkdir -p phase14/cache
exec 9>phase14/cache/fit.lock
flock -n 9
seq 0 3 | xargs -P4 -I@ env TAG=@ "$SIM" phase14/generate.py
printf '%s\n' gru tcn fno 3 0 1 2 | xargs -P3 -I@ env ARM=@ "$ML" phase14/train14.py
"$ML" phase14/train14.py
