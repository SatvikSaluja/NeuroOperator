#!/usr/bin/env bash
# Portable sequential path. Start at project root with SIM, ML and simulator dependencies installed.
set -eo pipefail
source env.sh
mkdir -p phase15/{cache,raw}
"$SIM" phase15/download.py
"$SIM" phase15/allen.py
for i in 0 1 2 3;do SLOT=$i "$SIM" phase15/neuron_data.py;done
"$SIM" phase15/stress.py
for sys in lv heat hh hnn;do
  "$SIM" phase15/policy_data.py "$sys" 0 1
  "$ML" phase15/policy.py "$sys"
  "$ML" phase15/models.py "$sys"
  "$ML" phase15/predict.py "$sys"
  "$ML" phase15/evaluate.py "$sys"
  "$ML" phase15/controls.py "$sys"
  "$ML" phase15/adapt.py "$sys"
done
"$ML" phase15/controls.py stress
"$ML" phase15/report.py
"$ML" phase15/provenance.py
"$ML" phase15/test.py
if [[ "${1:-}" == legacy ]];then
 "$SIM" phase15/inputs.py
 for i in {0..7};do PART=$i "$SIM" phase15/hnn.py;done
 "$SIM" phase15/weak.py
 "$SIM" phase15/audit.py
 "$SIM" phase15/check_complete.py
fi
