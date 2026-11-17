#!/usr/bin/env bash
# Bounded local continuation after an interruption. Initial 38,624 HNN records
# and the first three groups of model fits should already be complete.
set -euo pipefail
cd "$(dirname "$0")"/..
source phase3/env.sh
test ! -e phase5/STOP
if [[ ${1:-} == status ]];then
 python3 - <<'PY'
from pathlib import Path
import json,fcntl
L=Path('phase5/logs')
for key in ('powered','recovery','aux','resolution','grid_transfer','adtrain','multitask','neural','risk','release','full','inverse','perturb'):
 p=L/(key+'.lock')
 if not p.exists():continue
 with p.open() as f:
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:print(key,'active',f.read().strip())
for k in ('resolution','grid_transfer','adaptive_train','calibrated','multitask','fitted_state','full','inverse','hnn_replay','clock_predictions'):
 f=L/(k+'.json')
 if f.exists():
  a=json.loads(f.read_text());print(k,{j:v for j,v in a.items() if j not in ('pid','elapsed','active')})
for f in ('release.log','risk.log','transport.log'):
 p=L/f
 if p.exists(): print(f,p.read_text().strip().splitlines()[-1:])
PY
 exit
fi
if [[ ${1:-} == validation ]];then exec timeout -k 30s 17000 bash phase5/validate.sh; fi
exec 8>phase5/logs/continuation.lock
flock -n 8 || exit 1
if [[ ${1:-} != after ]];then
  bash phase5/build.sh
  timeout -k 20s 6150 "$SIM" -u phase5/resolution.py >>phase5/logs/resolution.log 2>&1 & r=$!
  (timeout -k 15s 1800 "$SIM" -u phase5/fitstep.py >>phase5/logs/fitstep.log 2>&1 && timeout -k 20s 3500 "$SIM" -u phase5/reference_cohort.py >>phase5/logs/reference_cohort.log 2>&1) & g=$!
  (timeout -k 15s 4700 "$ML" -u phase5/adapt_train.py >>phase5/logs/adapt_train.log 2>&1 && timeout -k 15s 2300 "$ML" -u phase5/risk.py >>phase5/logs/risk.log 2>&1) & a=$!
  timeout -k 15s 2450 "$ML" -u phase5/transport.py >>phase5/logs/transport.log 2>&1 & t=$!
  timeout -k 15s 3500 "$ML" -u phase5/fitted_train.py >>phase5/logs/fitted_train.log 2>&1 & n=$!
  for id in "$a" "$t" "$n" "$r" "$g";do wait "$id";done
else
  # Join this session's already launched trainers. No duplicate execution.
  end=$((SECONDS+4100))
  while ! python3 - <<'PY'
from pathlib import Path
import json
L=Path("phase5/logs")
complete=lambda name:(L/(name+".json")).exists() and json.loads((L/(name+".json")).read_text()).get('complete')
lines=lambda name:(L/(name+".log")).read_text().count('multitask-transport-gated-8192-9600-')
ok=complete('fitted_state') and lines('transport')>=3 and (L/'risk_fit.json').exists() and len(json.loads((L/'risk_fit.json').read_text()))==4 and (L/'adaptive_train.json').exists() and 'completed' in json.loads((L/'adaptive_train.json').read_text())
raise SystemExit(not ok)
PY
  do
    test ! -e phase5/STOP && ((SECONDS<end)) || exit 1
    sleep 20
  done
fi
exec timeout -k 30s 17000 bash phase5/validate.sh
