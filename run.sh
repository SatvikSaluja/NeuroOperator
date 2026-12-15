#!/usr/bin/env bash
set -eu
source env.sh
bash setup.sh
"$SIM" simulate.py >out/pilot.log
"$SIM" generate.py >out/generation.log 2>&1
"$SIM" control.py simulate >out/control.log 2>&1
"$SIM" offgrid.py >out/off.log 2>&1
"$SIM" repeats.py >out/repeats.log 2>&1
bash archive/scripts/fit.sh
"$ML" control.py fit >>out/control.log
bash archive/scripts/finish.sh
