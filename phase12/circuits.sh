set -eo pipefail
source env.sh
export END_TIME=$(($(date +%s)+2580))
seq 0 4 | xargs -P5 -I@ env PART=@ "$SIM" phase12/circuit_data.py
seq 0 2 | xargs -P3 -I@ env PART=@ "$ML" phase12/coupled.py
"$ML" phase12/coupled.py
