#!/usr/bin/env bash
set -euo pipefail
bash setup.sh
source phase2/env.sh
mkdir -p phase2/{sim,results,figures,checkpoints}
r=phase2/results
"$SIM" phase2/acquire.py pilot
"$ML" phase2/audit.py
"$SIM" phase2/acquire.py train
"$SIM" phase2/acquire.py hold
"$SIM" phase2/fixed.py
"$SIM" phase2/intervene.py
"$SIM" phase2/replicate.py
"$ML" - <<'PY'
from study import *
for spec,seeds in json.loads((root/'fits.json').read_text()).items():
    for s in seeds: fit(spec,s)
PY
"$ML" phase2/align.py
"$ML" phase2/eval2.py
"$ML" phase2/distribution.py
"$ML" phase2/mechanism.py
"$SIM" phase2/replay.py
"$ML" phase2/new_inverse.py
"$SIM" phase2/mixed.py
"$ML" phase2/geometry.py
"$ML" phase2/diagnostics.py
"$ML" phase2/resolution.py
"$ML" phase2/bench.py
"$ML" phase2/plots.py
"$ML" phase2/tests.py
