#!/usr/bin/env bash
set -eu
source env.sh
pids=()
for group in 'fno mlp' 'film deep' 'small half cnn' 'low blind'; do
    "$ML" train.py $group > out/${group%% *}.log 2>&1 &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
