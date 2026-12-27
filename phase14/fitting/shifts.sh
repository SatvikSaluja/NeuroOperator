set -eo pipefail
source phase14/fitting/env.sh
git diff --quiet HEAD -- phase14/fitting/threshold.json
for SHIFT in standard triangle basket 256 512 real;do
 test -s "phase14/fitting/${SHIFT}_pairs.csv" && continue
 SHIFT=$SHIFT "$ML" phase14/fitting/fallback.py
done
