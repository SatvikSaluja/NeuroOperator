set -eo pipefail
source env.sh
exec 9>phase19/cache/network.lock
flock -n 9
for group in protocol screen replicate external; do
 seq 0 1|xargs -P2 -I@ "$SIM" phase19/get.py "$group" @
 "$SIM" phase19/native19.py "$group"
done
