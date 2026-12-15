#!/usr/bin/env bash
set -eu
source env.sh
"$ML" evaluate.py >out/selection.log
"$ML" inverse.py >out/pair.txt
"$ML" optimize.py solve >out/adam.log
"$SIM" optimize.py replay >>out/adam.log
"$ML" benchmark.py >out/benchmark.txt
"$ML" analysis.py >out/statistics.txt
"$ML" figures.py
"$ML" test_study.py >out/tests.log 2>&1
