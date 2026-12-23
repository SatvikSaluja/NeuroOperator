#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/scale-v1
exec 8>"$d/cal.lock"
flock -n 8 || exit 75
timeout 1000 bash -c 'until test -f phase6/scale-v1/data/ring-0127.npz;do test ! -f phase6/STOP || exit 1; sleep 5;done'
for group in cal shift; do timeout 480 "$SIM" phase6/reliability_data.py phase6/scale.json "$group" >>"$d/$group.log" 2>&1;done
