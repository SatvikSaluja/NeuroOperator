set -eo pipefail
source env.sh
for n in lv heat hh;do "$SIM" phase15/policy_data.py "$n" 0 1;done
seq 0 1|xargs -P2 -I@ "$SIM" phase15/policy_data.py hnn @ 2
