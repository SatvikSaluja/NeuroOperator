set -eo pipefail
exec 9>phase14/cache/fit/lock
flock -n 9
export PYTHONPATH="$PWD/.local:$PWD/phase14/fitting" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 I3_FIT=1
unset DISPLAY
test "$(nproc --all)" -ge 8
test "$(cat /sys/class/power_supply/AC*/online)" = 1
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
