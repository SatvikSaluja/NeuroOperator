set -eo pipefail
source env.sh
export SIM_SITE=$("$SIM" -c 'import sys;print(sys.path[-1])')
for REGIME in speed cal long outside basket; do
 export REGIME
 if [[ $REGIME = basket ]]; then git ls-files --error-unmatch phase14/controls/cutoff.json; fi
 "$ML" phase14/controls/diagnose.py
done
