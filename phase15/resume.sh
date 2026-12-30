#!/usr/bin/env bash
# Invoke from repository root. Cache paths are relative to that directory.
set -eo pipefail
source env.sh
mkdir -p phase15/{cache,raw}
run(){
  local unit=$1 cores=$2 memory=$3 script=$4
  if ! systemctl --user is-active --quiet "$unit";then
    systemd-run --user --collect --unit="$unit" --working-directory="$PWD" -p Nice=12 -p MemoryMax="$memory" -p RuntimeMaxSec=46800 taskset -c "$cores" bash "$script"
  fi
}
if [[ "${1:-}" == distributed ]];then
  "$SIM" phase15/inputs.py
  bash phase15/remote.sh resume
  bash phase15/remote.sh boost
  if ! systemctl --user is-active --quiet collect15;then
    systemd-run --user --collect --unit=collect15 --working-directory="$PWD" -p Nice=16 -p MemoryMax=1300M -p RuntimeMaxSec=360000 taskset -c 11 bash phase15/collect.sh
  fi
fi
run data15 8-11 2400M phase15/generate.sh
run policydata15 8-11 1150M phase15/policy_data.sh
run policies15 8-11 1600M phase15/policies.sh
run train15 12-15 5300M phase15/train.sh
run predict15 8-11 2100M phase15/predict.sh
run finalize15 8-11 2100M phase15/finalize.sh
if [[ ! -e phase15/cache/stress1015.npz ]] && ! systemctl --user is-active --quiet stress15;then
  systemd-run --user --collect --unit=stress15 --working-directory="$PWD" -p Nice=16 -p MemoryMax=700M -p RuntimeMaxSec=7200 taskset -c 8-11 "$SIM" phase15/stress.py
fi
run optimizer15 8-11 1750M phase15/controls.sh
run adapt15 8-11 1500M phase15/adapt.sh
