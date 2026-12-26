set -eo pipefail
source env.sh
mkdir -p phase13/cache
"$SIM" phase13/chirp.py
for a in tcn fno;do
 printf '%s\n' 11 29 67 | xargs -P3 -I@ env SEED=@ ARM=$a "$ML" phase13/controls.py
done
"$ML" phase13/controls.py
