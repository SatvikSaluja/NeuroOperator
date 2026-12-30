set -eo pipefail
source env.sh
exec 9>phase15/cache/middle.lock
flock -n 9
if [[ $(wc -l <phase15/hosts.txt) != 4 ]];then echo 'Host replay missing';exit 1;fi
sync_slots() {
  for i in 3 5;do
    ip=207; p=0; if [[ $i == 5 ]];then ip=168;p=1;fi
    cmd="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -i $HOME/.ssh/neurooperator_i$i -p2222"
    find phase15/cache/jac -name '*.npz' -printf '%f\n' | awk -F- -v p="$p" '($3=="cma" || $3=="hybrid") && $2%2==p' |
    timeout 60 rsync --files-from=- --ignore-existing -az -e "$cmd" phase15/cache/jac/ "satvik@192.168.29.$ip:neuro-i$i/phase15/cache/jac/" || echo 'Sync unavailable. Dell continues independently.'
  done
}
seq 0 7|xargs -P8 -I@ env PART=@ MIDDLE=1 "$SIM" phase15/hnn.py &
pid=$!
while kill -0 "$pid" 2>/dev/null;do sleep 90;sync_slots;done
wait "$pid"
sync_slots
