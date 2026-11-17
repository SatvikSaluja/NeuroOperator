#!/usr/bin/env bash
# One bounded local continuation after loss of power. No scheduled tasks.
set -euo pipefail
cd "$(dirname "$0")"/..
source phase3/env.sh
exec 7>phase5/logs/powered.lock
flock -n 7 || exit 1
limit=$((SECONDS+21600))
until PYTHONPATH=phase5 "$SIM" -c 'from common import resources;raise SystemExit(resources()["workers"]<1)'; do
 test ! -e phase5/STOP && ((SECONDS<limit)) || exit 1
 sleep 30
done
date -u
if [[ -s phase5/locked/freeze.json ]];then
  exec timeout -k 30s 17000 bash phase5/RESTART.sh validation
fi
exec timeout -k 30s 21600 bash phase5/RESTART.sh
