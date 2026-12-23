#!/usr/bin/env bash
# Run from a full git clone after bash install.sh. Retains archived results.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
export ML=$(realpath -s "$ML") SIM=$(realpath -s "$SIM")
export PYTHONPATH="${H5PY_PATH:-}:$PYTHONPATH" MPLBACKEND=Agg
export END_TIME=$(($(date +%s)+7200))
mkdir -p phase8/cache
exec 8>phase8/cache/evaluation.lock
flock -n 8 || exit 75
root=$PWD
stage(){
 test ! -f "$root/phase8/STOP"
 test "$(date +%s)" -lt "$END_TIME"
 for b in /sys/class/power_supply/BAT*/capacity; do
  if test -e "$b" && [[ $(cat "${b%/*}/status") == Discharging ]] && (( $(cat "$b") < 35 )); then echo 'Battery below 35%'; exit 75;fi
 done
 echo "$(date -u) $*" | tee -a "$root/phase8/cache/replay.log"
 timeout 1200 "$@"
}
trap 'echo "Stopped at $BASH_COMMAND" >>"$root/phase8/cache/replay.log"' ERR
if [[ ${1:-} != --resume-audit ]];then stage bash phase8/replay7.sh;fi
stage "$ML" phase8/clonecheck.py
work="$root/phase8/cache/fresh/phase7/cache/repro"
sha256sum -c phase8/support.sha256
unzip -oq phase8/support.zip -d "$work"
mkdir -p "$work/phase8/cache"
cp phase8/*.py phase8/design.json "$work/phase8/"
cd "$work"
ml(){ stage "$ML" "phase8/$1.py" phase8/design.json "${@:2}"; }
sim(){ stage "$SIM" "phase8/$1.py" phase8/design.json "${@:2}"; }
ml outside
ml native
for v in L5 L2 threshold feedback;do sim generate "$v";done
ml cell
ml cell_eval curve
ml cell_eval all
ml latency
ml matched context
ml matched joint
sim switch
ml switch_eval
ml probes
ml edit_control
ml feedback
ml bins
sim sync_sim
ml drift
for n in 16 32 64 128;do sim bench_sim scale "$n";done
ml scale
ml reclock
sim bench_sim inverse 16
ml infer fit
sim replay
ml infer report
sim refchecks jac
ml sensitivity
stage "$ML" phase8/compare.py "$root/phase8"
