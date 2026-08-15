#!/usr/bin/env bash
set -euo pipefail
sha256sum -c phase4/frozen
bash setup.sh
source phase3/env.sh
mkdir -p phase4/{ck,data}
"$SIM" phase4/sim.py
"$SIM" phase4/cap.py
"$ML" phase4/state.py
"$ML" phase4/probe.py
"$ML" phase4/analysis4.py jobs
"$SIM" phase4/sim.py replay
"$ML" phase4/analysis4.py
"$ML" phase4/diagnose.py
"$SIM" phase4/cost.py solver
"$ML" phase4/cost.py
"$ML" phase4/verify.py
"$ML" phase4/figure.py
