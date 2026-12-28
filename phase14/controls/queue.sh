#!/bin/bash
set -eo pipefail
source env.sh
F=phase14/controls
mkdir -p phase14/cache/control
exec 8>phase14/cache/control/lock
flock -n 8
export SIM_SITE=$("$SIM" -c 'import sys;print(sys.path[-1])')
while systemctl --user is-active --quiet fit14 || [[ $(find phase14/cache/fit/jobs -name '*.npz' | wc -l) -lt 1392 ]]; do
    test ! -e "$F/STOP"
    sleep 300
done
test ! -e "$F/STOP"
REQUIRE_ALL=1 "$ML" phase14/fitting/distribute.py
"$SIM" "$F/fits.py"
PYTHONPATH=phase14/cache/efel "$ML" "$F/allen.py"
"$SIM" "$F/combine.py"
for REGIME in outside basket long; do
    export REGIME
    seq 0 7 | xargs -P8 -I@ env SLOT=@ "$ML" "$F/timed.py"
    "$SIM" "$F/tables.py"
    "$SIM" "$F/combine.py"
done
