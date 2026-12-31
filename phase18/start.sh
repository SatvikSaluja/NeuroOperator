set -eo pipefail
source env.sh
bash phase18/qc.sh
"$ML" phase18/passive.py
"$ML" phase18/scoring.py passive
