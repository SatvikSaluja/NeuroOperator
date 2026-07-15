#!/usr/bin/env bash
set -eu
source env.sh
for i in {1..300}; do
  if [ "$(ls out/*.pt|wc -l)" = 36 ] && [ -f data/double_31.npz ] && grep -q '^{"wall"' out/generation.log; then break; fi
  sleep 1
done
"$ML" evaluate.py >out/selection.log
"$ML" optimize.py solve >out/adam.log
"$SIM" optimize.py replay >>out/adam.log
"$ML" inverse.py >out/pair.txt
"$ML" benchmark.py >out/benchmark.txt
for i in {1..120}; do
  if grep -q '^[0-9]' out/repeats.log; then break; fi
  sleep 1
done
"$ML" analysis.py >out/statistics.txt
"$ML" test_study.py >out/tests.log 2>&1
