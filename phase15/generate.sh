set -eo pipefail
source env.sh
seq 0 3|xargs -P4 -I@ env SLOT=@ "$SIM" phase15/neuron_data.py
