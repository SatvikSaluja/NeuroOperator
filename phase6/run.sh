#!/usr/bin/env bash
# From the root: bash phase6/run.sh [path/to/config.json]
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
export MPLBACKEND=Agg
conf=${1:-phase6/config.json}
read -r id END_TIME < <(python3 - "$conf" <<'PY'
import json,time,sys,re
c=json.load(open(sys.argv[1]))
assert re.fullmatch('[A-Za-z0-9_-]+',c['id']) and 0<c['hours']<=8
assert c['cells']==['E','I'] and c['stimuli']==['step','ramp','noise','synaptic']
assert c['samples']==128 and c['bin']==.5 and c['dt']==.025
assert c['splits']['pair']<=c['splits']['test'] and c['splits']['calibration']>=10 and c['splits']['train']>=25
assert c['models'] and set(c['models'])<=set(('fno','deep','tcn','gru'))
print(c['id'],int(time.time()+3600*c['hours']))
PY
)
export END_TIME
dir=phase6/$id
mkdir -p "$dir"
exec 9>"$dir/run.lock"
flock -n 9 || exit 1
if [[ -f $dir/settings.json ]]; then cmp "$dir/settings.json" "$conf";else cp "$conf" "$dir/settings.json";fi
stage=setup
trap 'echo "failed at $stage $(date -u)" >> "$dir/failures.log"' ERR
if [[ ! -e .local/hnn_core/mod/x86_64/libnrnmech.so ]];then bash setup.sh;fi
execute_stage(){
 local remaining=$((END_TIME-$(date +%s)))
 ((remaining>0)) && [[ ! -e phase6/STOP ]] || return 1
 timeout -k 15s "$remaining" "$@" 2>&1 |tee -a "$dir/$stage.log"
}
stage=sim
execute_stage "$SIM" -u phase6/sim.py "$conf"
for stage in deriv four clock20 clock80 layer5 E I;do
 execute_stage "$SIM" -u phase6/extra.py "$conf" "$stage"
done
for stage in fit evaluate;do execute_stage "$ML" -u "phase6/$stage.py" "$conf";done
stage=audit
execute_stage "$ML" phase6/audit.py "$conf"
stage=page
execute_stage "$ML" phase6/page.py "$conf"
stage=replay
for n in 2 4; do execute_stage "$SIM" phase6/replay.py "$conf" "$n"; done
stage=summary
execute_stage "$ML" phase6/summary.py "$conf"
stage=paired_cells
execute_stage "$ML" phase6/paired_cells.py "$conf"
stage=threshold
execute_stage "$SIM" phase6/threshold.py "$conf" generate
execute_stage "$ML" phase6/threshold.py "$conf" report
stage=audit
execute_stage "$ML" phase6/audit.py "$conf"
stage=check
execute_stage "$ML" phase6/check.py "$conf"
