#!/usr/bin/env bash
# Dependency-ordered, finite evaluation. Completed batch files are verified on resume.
set -euo pipefail
cd "$(dirname "$0")"/..
source phase3/env.sh
mkdir -p phase5/logs
exec 9>phase5/logs/release.lock
flock -n 9 || { echo 'validation is already running'; exit 0; }
stage() {
  local label="$1"
  shift
  test ! -e phase5/STOP
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$label" | tee -a phase5/logs/release.log
  if ! timeout -k 30s 7000 "$@" >>"phase5/logs/$label.log" 2>&1; then
    tail -12 "phase5/logs/$label.log"
    echo "failed $label" | tee -a phase5/logs/release.log
    exit 1
  fi
}
if [[ ! -s phase5/locked/freeze.json ]];then
  stage freeze "$ML" phase5/protocol.py --lock
  git add -- phase5/locked phase5/PROTOCOL.md
  if ! git diff --cached --quiet -- phase5/locked phase5/PROTOCOL.md;then
    git -c user.name='NeuroOperator research archive' -c user.email=archive@localhost commit -qm 'Lock evaluated checkpoints, risk rules and numerical coefficients before independent testing' -- phase5/locked phase5/PROTOCOL.md
  fi
fi
workers="${NWORKERS:-3}"
stage confirmation_all "$ML" -u phase5/assay.py confirm "$workers"
stage heldout "$ML" -u phase5/assay.py full "$workers"
stage forward "$ML" -u phase5/forward5.py
stage intervals "$ML" -u phase5/uncertainty.py
stage high_contrast "$SIM" -u phase5/extra_hnn.py contrast "$workers"
stage local_contrast "$ML" -u phase5/assay.py perturb "$workers"
stage sensitivity "$ML" -u phase5/mechanism.py
stage bank "$ML" -u phase5/assay.py inverse "$workers"
stage decode "$ML" -u phase5/decoding.py
stage replay_hnn "$SIM" -u phase5/extra_hnn.py replay "$workers"
stage replay_results "$ML" -u phase5/decoding.py replay
stage clock_forecast "$ML" -u phase5/transfer_clock.py "$workers"
stage clock_results "$ML" -u phase5/transfer_clock.py evaluate
stage convergence "$SIM" -u phase5/convergence.py
stage trials "$ML" -u phase5/registry.py
stage stock_clock "$SIM" -u phase5/bench5.py stock
stage compiled_clock "$ML" -u phase5/bench5.py compiled
stage cost_results "$ML" -u phase5/bench5.py summary
stage replication "$ML" -u phase5/recheck.py
echo "complete" | tee -a phase5/logs/release.log
