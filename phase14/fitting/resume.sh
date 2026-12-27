#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source phase14/fitting/env.sh
left=$(($(date -ud '2027-01-19' +%s)-$(date +%s)))
test "$left" -gt 0
if ! systemctl --user is-active --quiet fit14 && [ ! -s phase14/fitting/time.csv ];then
 bash phase14/fitting/launch.sh
fi
function start_if_missing() {
 if ! systemctl --user is-active --quiet "$1";then
 systemd-run --user --unit="$1" --collect --working-directory="$PWD" --property=RuntimeMaxSec="$left" --property=Nice=5 bash "phase14/fitting/$2.sh"
 fi
}
if [ ! -s phase14/fitting/gate.csv ];then
 test -f phase14/cache/fit/diff/basket63.npz || start_if_missing diff14 diff
 start_if_missing sens14 sensitivity
fi
