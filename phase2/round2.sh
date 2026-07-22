set -eu
source phase2/env.sh
"$ML" phase2/study.py 11 B-pop-compact-256-mse-80 B-pop-compact-512-mse-80 B-nom-compact-256-mse-80 B-pop-compact-256-deriv-80 B-pop-compact-256-multi-80 B-pop-compact-256-spectral-80 B-pop-compact-256-equal-80 B-pop-compact-256-mse-160 >phase2/results/ablate.log &
p=$!
"$ML" phase2/study.py 11 A-nom-compact-256-mse-80 A-nom-compact-256-deriv-80 A-nom-compact-256-mse-160 >phase2/results/fixed.log &
q=$!
wait "$p" "$q"
