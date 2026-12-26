set -eo pipefail
source env.sh
mkdir -p phase13/cache
for b in 1 8 32; do
 for t in 0 1 2; do
  for s in 0 11 29 67; do
   test -f phase13/cache/$t-$b-$s.npz && continue
   py=$ML
   if [ "$s" = 0 ];then py=$SIM;fi
   "$py" phase13/bench.py "$t" "$b" "$s"
  done
 done
done
"$ML" phase13/report.py
