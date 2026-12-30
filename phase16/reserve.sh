set -eo pipefail
source env.sh
exec 9>phase16/cache/reserve.lock
flock -n 9
g++ -O3 -shared -fPIC phase16/hh.cpp -o phase16/cache/feedback.so.$$ && mv phase16/cache/feedback.so.$$ phase16/cache/feedback.so
"$ML" phase16/reserve.py
