set -eo pipefail
source env.sh
mkdir -p phase18/cache
exec 9>phase18/cache/qc.lock
flock -n 9
seq 0 2|xargs -P3 -I@ "$SIM" phase18/preprocessing_validation.py @
"$SIM" phase18/preprocessing_validation.py
