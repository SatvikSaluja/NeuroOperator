#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source phase3/env.sh
export SIM ML
case "${1:-all}" in
status) "$SIM" phase5/status.py; exit ;;
sim|train|all) ;;
*) echo "Use status, sim, train or all"; exit 2 ;;
esac
if [ -e phase5/STOP ]; then echo "STOP is set. Clear only to intentionally resume."; exit 1; fi
if [ ! -f .local/hnn_core/mod/x86_64/libnrnmech.so ]; then bash setup.sh; fi
"$SIM" -c 'import sys;sys.path.insert(0,"phase5");from plan import load;load()'
"$SIM" phase5/launch.py "${1:-all}"
"$SIM" phase5/status.py
