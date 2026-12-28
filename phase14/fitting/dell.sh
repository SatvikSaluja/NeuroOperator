set -eo pipefail
exec 9>phase14/cache/fit/lock
flock -n 9
export PYTHONPATH="$PWD/.local" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DISPLAY
export DELL_POWER=1
PYTHONPATH="$PYTHONPATH:$PWD/phase14/fitting" env/bin/python -c 'from power14 import wait_for_power; wait_for_power()'
env/bin/python phase14/fitting/methods.py
env/bin/python phase14/fitting/physical.py
export HOST_ROLE=dell SLOTS=8
seq 0 7 | xargs -P8 -I@ env SLOT=@ env/bin/python phase14/fitting/distribute.py
