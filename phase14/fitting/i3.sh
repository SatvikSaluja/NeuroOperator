set -eo pipefail
exec 9>phase14/cache/fit/lock
flock -n 9
export PYTHONPATH="$PWD/.local:$PWD/phase14/fitting" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DISPLAY
test "$(nproc --all)" -ge 8
export DELL_POWER=1
PYTHONPATH="$PYTHONPATH:$PWD/phase14/fitting" env/bin/python -c 'from power14 import wait_for_power; wait_for_power()'
env/bin/python phase14/fitting/methods.py
env/bin/python -c 'from i5 import batch; print("pilot ratio",batch(1,True)/batch(2,True))'
HOST_ROLE=adam env/bin/python phase14/fitting/i3fit.py &
adam=$!
HOST_ROLE=parallel nice -n 3 env/bin/python phase14/fitting/i3fit.py &
parallel=$!
HOST_ROLE=parallel nice -n 10 env/bin/python phase14/fitting/i3fit.py &
extra=$!
wait "$extra"
wait "$adam"
wait "$parallel"
