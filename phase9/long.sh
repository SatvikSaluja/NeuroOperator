#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export END_TIME=$(date -ud '2026-12-29 20:00 UTC' +%s)
exec 8>phase8/cache/depth.lock
flock -n 8 || exit 75
jobs=()
for i in 0 1 2;do
 timeout 900 "$ML" phase9/long.py phase8/design.json "$i" &
 jobs+=($!)
done
timeout 300 "$SIM" phase9/long_sim.py phase8/design.json
rc=0
for j in "${jobs[@]}";do wait "$j" || rc=$?;done
((rc==0))
timeout 200 "$ML" phase9/long.py phase8/design.json score
