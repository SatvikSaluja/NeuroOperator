#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
source env.sh
export END_TIME=$(date -u -d '2026-12-31 20:00' +%s)
case "$1" in
 grid)
 seq 0 3 | xargs -P 3 -n1 "$SIM" phase10/grid_sim.py
 "$ML" phase10/grid_fit.py ;;
 human)
 if [ ! -s phase10/trainval.csv ]; then
  PYTHONPATH=phase9:$PYTHONPATH "$SIM" phase10/extract_human.py
 fi
 "$ML" phase10/human_fit.py ;;
 horizon)
 "$SIM" phase10/horizon_sim.py
 "$ML" phase10/horizon_fit.py ;;
 *) exit 2 ;;
esac
