set -eo pipefail
source phase14/fitting/env.sh
while systemctl --user is-active --quiet diff14;do sleep 60;done
test -f phase14/cache/fit/diff/basket63.npz
printf '%s\n' jac spike|xargs -P2 -I@ env ARM=@ "$ML" phase14/fitting/sensitivity.py
"$ML" phase14/fitting/sensitivity.py
