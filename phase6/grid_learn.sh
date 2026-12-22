#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/grid-v1
exec 8>"$d/fit.lock"
flock -n 8 || exit 75
timeout 1800 "$ML" - <<'PY'
from pathlib import Path
import time
while not all(Path(f'phase6/grid-v1/data/{k}-{i}-{n}.npz').exists() for i in range(120) for k in ['ref','fast'] for n in [40,160]):
    if Path('phase6/STOP').exists():raise SystemExit(1)
    time.sleep(4)
PY
timeout 600 "$ML" phase6/grid_fit.py train
