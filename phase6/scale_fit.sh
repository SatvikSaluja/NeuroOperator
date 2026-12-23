#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
size=$1
[[ $size == 384 || $size == 1536 ]] || exit 2
d=phase6/scale-v1
exec 7>"$d/$size.lock"
flock -n 7 || exit 75
timeout 1200 "$ML" - "$size" <<'PY'
from pathlib import Path
import sys,time
n=int(sys.argv[1])
while not Path(f'phase6/scale-v1/data/pair-{n-1:04}.npz').exists():
    percent=Path('/sys/class/power_supply/BAT1/capacity')
    if Path('phase6/STOP').exists() or (percent.exists() and int(percent.read_text())<35):raise SystemExit(1)
    time.sleep(5)
PY
timeout 1200 "$ML" phase6/scale_fit.py phase6/scale.json "$size" >>"$d/fit-$size.log" 2>&1
