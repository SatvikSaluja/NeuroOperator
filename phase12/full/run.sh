#!/bin/bash
set -eo pipefail
source env.sh
mkdir -p phase12/cache/full
exec 9>phase12/cache/full/lock
flock -n 9
export FULL_CIRCUIT=1
export END_TIME=$(($(date +%s)+18000))
seq 0 2 | xargs -P3 -I@ env PART=@ "$ML" phase12/coupled.py
"$ML" phase12/coupled.py
