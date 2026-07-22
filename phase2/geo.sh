set -eu
source phase2/env.sh
"$SIM" phase2/replicate.py >phase2/results/replicate.log 2>&1 &
pids=($!)
for k in radius arrival cell pop;do
 "$ML" phase2/study.py 11,29,67 B-$k-hybrid-1024-mse-80 >phase2/results/$k.log &
 pids+=($!)
done
for p in "${pids[@]}";do wait "$p";done
