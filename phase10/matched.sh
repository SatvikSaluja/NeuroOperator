#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export END_TIME=$(date -u -d '2026-12-31 20:00' +%s)
mkdir -p phase10/cache/matched
exec 9>phase10/cache/matched/lock
flock -n 9 || exit 1
export MATCHED=1
seq 0 2 | xargs -P 3 -n1 "$SIM" phase10/grid_sim.py
"$ML" phase10/verify_matched.py
pids=()
for seed in 11 29 67; do
 SEED=$seed "$ML" phase10/matched.py >> phase10/cache/matched/$seed.log 2>&1 &
 pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
if [ "$fail" -eq 0 ] && [ ! -f phase10/matched_pairs.csv ]; then
 "$ML" phase10/matched.py
fi
exit "$fail"
