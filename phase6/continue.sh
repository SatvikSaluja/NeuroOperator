#!/usr/bin/env bash
# Restart after interruption when no active worker remains.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
exec 6>phase6/scale-v1/continue.lock
flock -n 6 || exit 75
test ! -f phase6/STOP
bash phase6/count.sh
bash phase6/scale.sh
bash phase6/reliability_data.sh
bash phase6/reliability.sh
python3 phase6/progress.py
