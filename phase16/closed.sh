set -eo pipefail
source env.sh
exec 9>phase16/cache/closed.lock
flock -n 9
seq 0 1 | xargs -P2 -I@ env SLOT=@ "$SIM" phase16/hnn_feedback.py
"$ML" phase16/hnn_feedback.py
