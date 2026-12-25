#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
mkdir -p phase11/cache
exec 7>phase11/cache/resume.lock
flock -n 7
bash phase11/library.sh
"$ML" phase11/library_manifest.py
"$ML" phase11/verify_library.py >phase11/library_check.txt
"$ML" phase11/prefix.py
"$SIM" phase11/audit.py
for r in 1 .8 .9 1.1 1.2; do RATIO=$r "$SIM" phase11/grid.py; done
"$ML" phase11/transfer.py
"$ML" phase11/resample.py
"$SIM" phase11/circuit_sim.py
"$ML" phase11/circuit.py
"$SIM" phase11/alias_sim.py
"$ML" phase11/alias_score.py
PHASE_OFFSET=1 "$SIM" phase11/alias_sim.py
"$ML" phase11/offset.py
for typ in 1 0; do
 REPLICATE=$typ "$SIM" phase11/alias_sim.py
 REPLICATE=$typ "$ML" phase11/offset.py
done
"$ML" phase11/verify_offsets.py
"$ML" phase11/figure.py
jobs11=()
for seed in 11 29 67; do
 bash phase11/worker.sh "$seed" >> phase11/cache/s$seed.log 2>&1 &
 jobs11+=("$!")
 LONG=1 SEED=$seed "$ML" phase11/train.py >> phase11/cache/h$seed.log 2>&1 &
 jobs11+=("$!")
done
"$ML" phase11/human.py >> phase11/cache/human.log 2>&1 &
jobs11+=("$!")
failed=0
for child in "${jobs11[@]}"; do wait "$child" || failed=1; done
"$ML" phase11/report.py
"$ML" phase11/summarize.py
"$ML" phase11/checkpoints.py
if [ "$failed" -eq 0 ]; then
 "$ML" phase11/finish.py
 "$ML" phase11/transfer.py
fi
exit "$failed"
