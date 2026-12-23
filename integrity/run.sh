#!/bin/bash
# Local archive audit. Requires the original historical caches.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH="${H5PY_PATH:-}:$PYTHONPATH"
export END_TIME=$(date -ud '2026-12-29 20:00 UTC' +%s)
sha256sum -c integrity/locked.sha256
sha256sum -c phase9/external.sha256
for task in regressions splits models recordings; do
 timeout 300 "$ML" "integrity/$task.py" phase8/design.json
done
"$ML" phase8/clonecheck.py
"$ML" phase9/check_long.py
"$ML" phase9/audit.py
"$ML" integrity/gates.py
