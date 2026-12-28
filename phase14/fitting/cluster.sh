set -eo pipefail
source phase14/fitting/env.sh
exec 9>phase14/cache/fit/lock
flock -n 9
test "$(nproc --all)" -ge 16
F=phase14/fitting
C=phase14/cache/fit
mkdir -p "$C/incoming"
"$ML" "$F/distribute.py"
function collect_dell() {
 while (( $(find "$C/incoming" -name '*.npz' | wc -l) < 240 )); do
    if rsync -az --timeout=90 --ignore-existing --include='*.npz' --exclude='*'       -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=8 -i $HOME/.ssh/neurooperator_i5 -p 2222"       satvik@192.168.29.168:neuro-i5/phase14/cache/fit/jobs/ "$C/incoming/"; then
       "$SIM" "$F/collect.py"
    else echo 'Dell unreachable, retrying in 15 min'; fi
    if (( $(find "$C/incoming" -name '*.npz' | wc -l) < 240 )); then sleep 900; fi
 done
 "$SIM" "$F/collect.py"
}
function run_group() {
 seq 0 "$(($2-1))" | xargs -P"$2" -I@ env HOST_ROLE="$1" SLOTS="$2" SLOT=@ "$ML" "$F/distribute.py"
}
collect_dell & sync_pid=$!
run_group single 8 & single_pid=$!
while systemctl --user is-active --quiet neuro14-search; do sleep 60; done
run_group parallel 2 & parallel_pid=$!
run_group adam 2 & adam_pid=$!
for pid in "$single_pid" "$parallel_pid" "$adam_pid" "$sync_pid"; do wait "$pid"; done
REQUIRE_ALL=1 "$ML" "$F/distribute.py"
"$ML" "$F/report.py"
