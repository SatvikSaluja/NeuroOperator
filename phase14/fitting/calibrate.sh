set -eo pipefail
source phase14/fitting/env.sh
exec 9>phase14/cache/fit/cal.lock
flock -n 9
printf '%s\n' 29 67|xargs -P2 -I@ env SEED=@ "$ML" phase14/fitting/net.py
"$ML" phase14/fitting/fallback.py
