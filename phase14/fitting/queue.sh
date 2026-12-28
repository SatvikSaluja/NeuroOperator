set -eo pipefail
source phase14/fitting/env.sh
exec 9>phase14/cache/fit/lock
flock -n 9
seq 0 3 | xargs -P4 -I@ env PART=@ "$SIM" phase14/fitting/physical.py
"$ML" phase14/fitting/net.py
"$ML" phase14/fitting/preflight.py
export FIT_WORKERS=$(( $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) >= 16 ? 12 : 8 ))
seq 0 "$((FIT_WORKERS-1))" | xargs -P"$FIT_WORKERS" -I@ env CORES=1 RANK=@ "$ML" phase14/fitting/run.py
CORES=8 "$ML" phase14/fitting/run.py
"$ML" phase14/fitting/report.py
