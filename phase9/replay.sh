#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export SIM=$(realpath -s "$SIM") ML=$(realpath -s "$ML")
root=$PWD
sha256sum -c integrity/locked.sha256
mkdir -p phase9/cache
exec 9>phase9/cache/synthetic.lock
flock -n 9 || exit 75
work=$root/phase9/cache/replay
mkdir -p "$work"/{phase6,phase7,phase8,phase9}
for n in 6 7 8 9;do cp phase$n/*.py "$work/phase$n/"; done
cp phase8/design.json "$work/phase8/"
cp phase9/long.sh "$work/phase9/"
cp env.sh "$work/"
ln -sfn "$root/.local" "$work/.local"
sha256sum -c phase8/locked_inputs.sha256
unzip -oq phase8/locked_inputs.zip -d "$work"
unzip -oq phase9/initial.zip -d "$work"
cd "$work"
source env.sh
export END_TIME=$(date -ud '2026-12-29 20:00 UTC' +%s)
for i in 0 1 2;do timeout 600 "$SIM" phase8/depth_sim.py phase8/design.json "$i";done
timeout 300 "$SIM" phase8/replicate.py phase8/design.json simulate
bash phase9/long.sh
"$ML" phase9/check_long.py
cmp "$root/phase9/long_pairs.csv" phase9/long_pairs.csv
diff <(cut -d, -f1-3,5- "$root/phase9/long_scores.csv") <(cut -d, -f1-3,5- phase9/long_scores.csv)
echo 'All continuation scores and intervals matched excluding time.'
cd "$root"
"$ML" integrity/check_replay.py "$work"
