set -eo pipefail
source phase14/fitting/env.sh
exec 9>phase14/cache/fit/diff.lock
flock -n 9
for MODE in pilot train valid basket;do
 MODE=$MODE "$SIM" phase14/fitting/differences.py
done
