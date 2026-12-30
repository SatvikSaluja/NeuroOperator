set -eo pipefail
for i in 3 5;do
 ip=207;slot=4;if [[ $i = 5 ]];then ip=168;slot=12;fi
 host=satvik@192.168.29.$ip
 cmd="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=6 -i $HOME/.ssh/neurooperator_i$i -p2222"
 case "$1" in
 start) $cmd "$host" "systemctl --user is-active --quiet node16" || { tar czf - env.sh phase15/{systems,common}.py phase16/{library.py,node.sh}|$cmd "$host" "cd neuro-i$i && tar xzf - && systemd-run --user --collect --unit=node16 --working-directory=\$PWD -p Nice=10 -p MemoryMax=1900M -p RuntimeMaxSec=360000 bash phase16/node.sh $slot 8"; } || rc=1;;
 watch) cat phase16/dell_watch.sh | $cmd "$host" "cd neuro-i$i && cat >phase16/dell_watch.sh && { systemctl --user is-active --quiet acwatch16 || systemd-run --user --collect --unit=acwatch16 --working-directory=\$PWD -p RuntimeMaxSec=360000 bash phase16/dell_watch.sh $slot; }" || rc=1;;
 status) $cmd "$host" "cd neuro-i$i; systemctl --user is-active node16 acwatch16; cat /sys/class/power_supply/BAT*/{status,capacity}; echo profiles; find phase16/cache -name 'hnn-*.npz'|wc -l; echo partial_tracesets; find phase16/cache -name 'part*.npz'|wc -l; journalctl --user -u node16 -n 1 --no-pager";;
 pull) rsync -az --ignore-existing --include='hnn-*.npz' --exclude='*' -e "$cmd" "$host:neuro-i$i/phase16/cache/" phase16/cache/ || rc=1;;
 esac
done
exit ${rc:-0}
