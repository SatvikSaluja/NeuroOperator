set -eo pipefail
source env.sh
mkdir -p phase13/cache
"$SIM" phase13/continuous_sim.py
printf '%s\n' 11 29 67 | xargs -P3 -I@ env SEED=@ "$ML" phase13/continuous.py
"$ML" phase13/continuous.py
