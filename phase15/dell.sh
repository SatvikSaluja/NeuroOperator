set -eo pipefail
export DELL_POWER=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD/.local
exec 9>phase15/cache/lock
flock -n 9
seq "$1" 2 7 | xargs -P4 -I@ env PART=@ env/bin/python phase15/hnn.py
