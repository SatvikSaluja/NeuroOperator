set -eo pipefail
source phase14/fitting/env.sh
exec 9>phase14/cache/fit/lock
flock -n 9
seq 0 3 | xargs -P4 -I@ env PART=@ "$SIM" phase14/fitting/physical.py
"$ML" phase14/fitting/net.py
"$ML" phase14/fitting/preflight.py
seq 0 7 | xargs -P8 -I@ env CORES=1 RANK=@ "$ML" phase14/fitting/run.py
CORES=8 "$ML" phase14/fitting/run.py
"$ML" phase14/fitting/report.py
