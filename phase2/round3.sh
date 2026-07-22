set -eu
source phase2/env.sh
for i in {1..500}; do
 if [ "$(ls phase2/sim/grow_*.npz|wc -l)" = 768 ]; then break; fi
 sleep 1
done
"$ML" phase2/study.py 11,29,67 B-pop-compact-1024-mse-80 > phase2/results/event.log &
p=$!
"$ML" phase2/study.py 11,29,67 B-nom-compact-1024-mse-80 > phase2/results/nominal.log &
q=$!
"$ML" phase2/study.py 11 select-pop-compact-512-mse-80 B-pop-hybrid-1024-mse-80 >phase2/results/strategy.log &
r=$!
for i in {1..500}; do
 if [ "$(ls phase2/sim/det_*.npz|wc -l)" = 256 ]; then break; fi
 sleep 1
done
"$ML" phase2/study.py 11,29,67 A-nom-compact-512-mse-80 >phase2/results/det512.log
wait "$p" "$q" "$r"
