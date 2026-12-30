set -eo pipefail
source env.sh
exec 9>phase16/cache/masked.lock
flock -n 9
seq 0 1 |xargs -P2 -I@ env SLOT=@ "$SIM" phase16/masked.py
"$ML" phase16/masked.py
