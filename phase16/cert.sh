set -eo pipefail
source env.sh
exec 9>phase16/cache/cert.lock
flock -n 9
for n in lv heat hh hnn;do
 [[ -f phase16/ceiling-$n.csv && ! -s phase16/cert_diff-$n.csv ]] || continue
 timeout 3600 "$ML" phase16/certificate.py "$n"
done
