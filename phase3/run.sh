#!/usr/bin/env bash
set -euo pipefail
bash setup.sh
source phase3/env.sh
mkdir -p phase3/{results,figures,ck,data}
"$SIM" phase3/generate.py pilot
"$SIM" phase3/generate.py main
"$ML" phase3/fit.py cache
"$ML" phase3/fit.py cache pool
for trio in 'graph node pool' 'weighted instant shuffled' 'paired secant'; do
    workers=()
    for name in $trio; do
        "$ML" phase3/fit.py 11,29,67 "$name" &
        workers+=($!)
    done
    for pid in "${workers[@]}";do wait "$pid";done
done
"$ML" phase3/assess.py
"$ML" phase3/sensitivity.py
"$ML" phase3/inference.py
"$SIM" phase3/generate.py replay
"$ML" phase3/inference.py check
for stage in coarse contrast bank;do "$SIM" phase3/generate.py "$stage";done
"$ML" phase3/multifidelity.py
"$ML" phase3/lowcheck.py
"$ML" phase3/followup.py
"$SIM" phase3/generate.py confirm
"$ML" phase3/followup.py check
"$ML" phase3/controls.py
"$SIM" phase3/bench.py hnn
"$ML" phase3/bench.py
"$ML" phase3/figures3.py
"$ML" phase3/tests.py
