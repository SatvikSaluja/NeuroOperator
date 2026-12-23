#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
mkdir -p phase9/cache
exec 8>phase9/cache/external.lock
flock -n 8 || exit 75
sha256sum -c integrity/locked.sha256
root=$PWD
work=$root/phase9/cache/external-reproduction
mkdir -p "$work"/{phase6,phase7,phase8,phase9}
for n in 6 7 8 9; do cp phase$n/*.py "$work/phase$n/"; done
cp phase7/sources.json "$work/phase7/"
cp phase8/{design.json,l5_weights.pt} "$work/phase8/"
cp phase9/{*.json,*.pt} "$work/phase9/"
export NEURO_EXTERNAL_CACHE="$root/phase9/cache"
ML=$(realpath -s "$ML")
cd "$work"
export PYTHONPATH="phase6:phase7:${H5PY_PATH:-}:$PYTHONPATH"
for step in fetch9 temperature windows9 evaluate summarize audit bridge bridge_summary sampling grid9; do
 echo "$step"
 timeout 2400 "$ML" phase9/$step.py phase8/design.json
done
sha256sum -c "$root/phase9/external.sha256"
