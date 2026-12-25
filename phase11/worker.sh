#!/bin/bash
set -eo pipefail
source env.sh
export SEED=$1
exec 9>phase11/cache/worker-$1.lock
flock -n 9
timeout 1800 "$ML" - <<'PY'
import time,pathlib,sys
sys.path.insert(0,'phase10')
from horizon_fit import guard
while not all(pathlib.Path(f'phase10/cache/grid/{t}-{i}.npz').exists() for t in range(3) for i in (51510,51511)):
 guard()
 time.sleep(5)
PY
"$ML" phase11/train.py
