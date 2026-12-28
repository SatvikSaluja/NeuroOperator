set -eu
if [[ $1 == lenovo ]]; then source env.sh; py=$SIM; else py=$PWD/env/bin/python; fi
systemd-run --user --collect --unit=observe14 --working-directory="$PWD" -p Nice=15 -p MemoryMax=192M -p CPUQuota=10% -p RuntimeMaxSec=1900800 --setenv=OPENBLAS_NUM_THREADS=1 /usr/bin/env "$py" phase14/fitting/observe.py "$1"
