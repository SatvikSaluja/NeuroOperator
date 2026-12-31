set -eo pipefail
source env.sh
mkdir -p phase19/cache
exec 9>phase19/cache/train.lock
flock -n 9
"$ML" phase19/learn.py prepare
seq 0 3 |xargs -P4 -I@ "$ML" phase19/learn.py @
