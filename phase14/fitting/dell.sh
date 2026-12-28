set -eo pipefail
exec 9>phase14/cache/fit/lock
flock -n 9
export PYTHONPATH="$PWD/.local" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DISPLAY
export REQUIRE_AC=1
test "$(cat /sys/class/power_supply/AC*/online)" = 1
env/bin/python phase14/fitting/methods.py
env/bin/python phase14/fitting/physical.py
export HOST_ROLE=dell SLOTS=8
seq 0 7 | xargs -P8 -I@ env SLOT=@ env/bin/python phase14/fitting/distribute.py
