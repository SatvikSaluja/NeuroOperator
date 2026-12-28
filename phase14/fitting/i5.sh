#!/bin/bash
set -eu
exec >> replay.log 2>&1
date -u
export PYTHONPATH="$PWD/.local" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for b in /sys/class/power_supply/BAT*/capacity; do
    [ -f "$b" ] || continue
    while [ "$(cat "$b")" -lt 35 ] && [ "$(cat "${b%/*}/status")" = Discharging ]; do
        sleep 30
    done
done
exec env/bin/python phase14/fitting/i5.py
