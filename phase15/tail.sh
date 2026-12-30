set -eo pipefail
export DELL_POWER=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD/.local
exec 9>phase15/cache/tail.lock
flock -n 9
seq 0 7 | xargs -P8 -I@ bash -c 'PART=$((1+2*(@%4))) TAIL=$((1+@/4)) env/bin/python phase15/hnn.py'
