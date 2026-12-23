#!/usr/bin/env bash
# Reproduce locked results in isolation. Never replace historical outputs.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
export MPLBACKEND=Agg PYTHONPATH="${H5PY_PATH:-}:$PYTHONPATH"
SIM=$(realpath -s "$SIM")
ML=$(realpath -s "$ML")
"$ML" -c 'import h5py,torch,scipy,matplotlib'
sha256sum -c phase7/inputs.sha256
mkdir -p phase7/cache
exec 7>phase7/cache/run.lock
flock -n 7 || exit 75
work="$PWD/phase7/cache/repro"
mkdir -p "$work"/{phase6/grid-v1,phase7/cache}
cp phase6/*.py phase6/*.json "$work/phase6/"
cp phase6/grid-v1/summary.csv "$work/phase6/grid-v1/"
cp phase7/*.py phase7/*.json "$work/phase7/"
unzip -qo phase7/inputs.zip -d "$work"
orig=$PWD
for f in phase7/cache/*.nwb; do if test -f "$f";then ln -sf "$PWD/$f" "$work/$f";fi; done
cd "$work"
export END_TIME=$(($(date +%s)+3600))
trap 'echo "Failed $BASH_COMMAND" >>run.log' ERR
job(){
 test ! -e "$orig/phase7/STOP"
 echo "$(date -u) $*" | tee -a run.log
 timeout 600 "$@"
}
assay(){ job "$ML" "phase7/$1.py" phase7/design.json "${@:2}"; }
job "$ML" phase7/fetch.py
assay extract
assay real nofit
assay real fitted
assay real noise
for l in L5 L2; do job "$SIM" phase7/simulate.py phase7/design.json "$l";done
job "$SIM" phase7/topo.py phase7/design.json
job "$ML" phase6/stress_eval.py phase6/stress.json cal,test,general frozen
job "$ML" phase6/stress_eval.py phase6/stress.json test mixed jitter rollout
job "$ML" phase6/check_eval.py phase6/check.json
assay screen
assay layer
job "$SIM" phase7/calcium_sim.py phase7/design.json
assay calcium
assay subgroups
assay threshold
for k in feedback drift range;do assay circuits "$k";done
assay resolution
job "$ML" phase7/verify.py
for f in "$orig"/phase7/*.csv "$orig"/phase7/cutoff.txt;do diff -q "$f" "phase7/${f##*/}";done
echo 'Phase 7 tables reproduced exactly.'
