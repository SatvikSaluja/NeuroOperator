set -eo pipefail
i3="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -i $HOME/.ssh/neurooperator_i3 -p2222"
i5="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -i $HOME/.ssh/neurooperator_i5 -p2222"
tar czf - phase15/{hnn.py,tail.sh}|$i3 satvik@192.168.29.207 'cd neuro-i3 && tar xzf - && systemd-run --user --collect --unit=tail15 --working-directory="$PWD" -p Nice=8 -p MemoryMax=1500M -p RuntimeMaxSec=1800 bash phase15/tail.sh'
for i in {1..25};do
 sleep 25
 bash phase15/remote.sh pull
 find phase15/cache/jac -name '*.npz' -printf '%f\n'|awk -F- '$3=="cma" && $2%2==1'|rsync --files-from=- --ignore-existing -az -e "$i5" phase15/cache/jac/ satvik@192.168.29.168:neuro-i5/phase15/cache/jac/
 if [[ $(find phase15/cache/jac -name '*.npz'|wc -l) == 1752 ]];then exit;fi
done
