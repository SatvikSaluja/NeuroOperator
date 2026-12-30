set -eo pipefail
source env.sh
"$ML" phase16/dad.py
"$ML" phase16/external.py
"$ML" phase16/reference_check.py
for n in lv heat hh;do "$SIM" phase16/ceiling.py "$n";done
"$ML" phase16/summary.py lv heat hh
for n in lv heat hh;do "$ML" phase16/reliable.py "$n";done
