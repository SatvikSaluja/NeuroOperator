#!/bin/bash
set -eo pipefail
source env.sh
export EXPAND=1
exec 8>phase11/cache/library.lock
flock -n 8
pids=()
for spec in 0:0:1 1:0:1 2:0:2 2:1:2; do
 IFS=: read -r t part parts <<< "$spec"
 PART=$part PARTS=$parts "$SIM" phase10/grid_sim.py "$t" &
 pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
