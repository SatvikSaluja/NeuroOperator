#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
exec 8>phase6/rings-v1/run.lock
flock -n 8 || exit 75
export MPLBACKEND=Agg END_TIME=$(($(date +%s)+10800))
trap 'echo "$(date -u) failed $BASH_COMMAND" >>phase6/rings-v1/failure.log' ERR
job(){ timeout "$((END_TIME-$(date +%s)>0 ? END_TIME-$(date +%s) : 1))" "$@"; }
if ! "$ML" - <<'PY'
from pathlib import Path
p=Path('phase6/cells-v1')
assert all((p/f'models/{j}-gru-{s}-24-512-all.pt').exists() for j in range(2) for s in (11,29,67))
assert all((p/f'data/{k}-{i:04}.npz').exists() for k,n in [('train',512),('validation',96)] for i in range(n))
PY
then job bash phase6/run.sh;fi
a=phase6/config2.json
b=phase6/morph.json
c=phase6/rings.json
for s in train validation test mixed pair four;do job "$SIM" phase6/acquire2.py "$a" "$s";done
for n in 2 4;do job "$SIM" phase6/replay.py "$a" "$n";done
job "$ML" phase6/train2.py "$a"
job "$ML" phase6/results2.py "$a"
for s in train validation test shift;do job "$SIM" phase6/morph_sim.py "$b" "$s";done
for seed in 11 29 67;do job "$ML" phase6/morph_fit.py "$b" "$seed";done
job "$ML" phase6/morph_eval.py "$b"
job "$ML" phase6/probe_clock.py "$b"
for n in 2 4 8;do
 job "$SIM" phase6/rings.py "$c" "$n"
 job "$SIM" phase6/clock2.py "$c" "$n" sim
 job "$ML" phase6/clock2.py "$c" "$n" gru
done
job "$ML" phase6/rings.py "$c" eval
job "$SIM" phase6/onset.py "$a" generate
job "$ML" phase6/onset.py "$a" eval
job "$ML" phase6/verify2.py
job "$ML" phase6/plot2.py
