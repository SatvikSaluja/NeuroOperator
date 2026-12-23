#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
mkdir -p phase9/cache
exec 8>phase9/cache/external.lock
flock -n 8 || exit 75
export PYTHONPATH="phase6:phase7:${H5PY_PATH:-}:$PYTHONPATH"
for step in fetch9 temperature windows9 evaluate summarize audit bridge bridge_summary sampling grid9; do
 echo "$step"
 timeout 2400 "$ML" phase9/$step.py phase8/design.json
done
