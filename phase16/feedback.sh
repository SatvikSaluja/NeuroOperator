set -eo pipefail
source env.sh
exec 9>phase16/cache/feedback.lock
flock -n 9
g++ -O3 -shared -fPIC phase16/hh.cpp -o phase16/cache/feedback.so.$$ && mv phase16/cache/feedback.so.$$ phase16/cache/feedback.so
seq 0 1 | xargs -P2 -I@ "$ML" phase16/feedback.py @
"$ML" phase16/feedback.py summary
