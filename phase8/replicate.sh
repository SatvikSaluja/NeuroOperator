#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH="${H5PY_PATH:-}:$PYTHONPATH"
export END_TIME=$(date -ud '2026-12-29 20:00 UTC' +%s)
exec 8>phase8/cache/evaluation.lock
flock -n 8 || exit 75
for b in /sys/class/power_supply/BAT*/capacity; do
 if [[ -f $b && $(cat "${b%/*}/status") == Discharging && $(cat "$b") -lt 35 ]]; then
   echo 'Paused below 35% on battery'; exit 75
 fi
done
sha256sum -c phase8/frozen.sha256
timeout 1200 "$SIM" phase8/replicate.py phase8/design.json simulate
timeout 300 "$ML" phase8/replicate.py phase8/design.json evaluate
