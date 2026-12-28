set -eo pipefail
exec 9>phase14/cache/fit/lock
flock -n 9
export PYTHONPATH="$PWD/.local" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DISPLAY
env/bin/python phase14/fitting/methods.py
env/bin/python phase14/fitting/physical.py
export HOST_ROLE=dell SLOTS=3
seq 0 2 | xargs -P3 -I@ env SLOT=@ env/bin/python phase14/fitting/distribute.py
