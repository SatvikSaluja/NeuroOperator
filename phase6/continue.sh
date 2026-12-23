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
source env.sh
timeout 300 "$ML" phase6/duration.py phase6/scale.json
"$ML" phase6/followup_checks.py
bash phase6/delta.sh
bash phase6/long.sh
