set -eo pipefail
source env.sh
mkdir -p phase13/cache
for n in 1 8; do
 "$SIM" phase13/speed.py "$n" sim
done
for n in 1 8; do
 "$ML" phase13/speed.py "$n" gru
done
"$ML" phase13/frontier.py
