set -eo pipefail
source env.sh
for n in lv heat hh;do
 seq 0 3 |xargs -P4 -I@ "$SIM" phase16/library.py "$n" @ 4 384
 "$SIM" phase16/ceiling.py "$n"
done
