set -eo pipefail
for i in 3 5; do
 ip=207; p=0; if [[ $i = 5 ]];then ip=168;p=1;fi
 host=satvik@192.168.29.$ip
 cmd="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -i $HOME/.ssh/neurooperator_i$i -p2222"
 case "$1" in
 rate) $cmd "$host" "cd neuro-i$i && echo i$i && env/bin/python -" <phase15/throughput.py || rc=1;;
 boost) $cmd "$host" "systemctl --user is-active --quiet jac15extra" || { tar czf - phase15/{hnn.py,dell.sh}|$cmd "$host" "cd neuro-i$i && tar xzf - && systemd-run --user --collect --unit=jac15extra --working-directory=\$PWD -p Nice=8 -p MemoryMax=900M -p RuntimeMaxSec=360000 bash phase15/dell.sh $p 1" || rc=1; };;
 resume) $cmd "$host" "systemctl --user is-active --quiet jac15" || { tar czf - phase15/{hnn.py,dell.sh,cache/input}|$cmd "$host" "cd neuro-i$i && tar xzf - && systemd-run --user --collect --unit=jac15 --working-directory=\$PWD -p Nice=8 -p MemoryMax=1800M -p RuntimeMaxSec=360000 bash phase15/dell.sh $p" || rc=1; };;
 pilot) tar czf - phase15/{hnn.py,dell.sh,cache/input}|$cmd "$host" "cd neuro-i$i; tar xzf -; PILOT=1 PART=$p DELL_POWER=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=\$PWD/.local env/bin/python phase15/hnn.py";;
 start) $cmd "$host" "cd neuro-i$i; systemd-run --user --collect --unit=jac15 --working-directory=\$PWD -p Nice=8 -p MemoryMax=1800M -p RuntimeMaxSec=360000 bash phase15/dell.sh $p";;
 pull) mkdir -p phase15/cache/jac; rsync -az --ignore-existing --include='*.npz' --exclude='*' -e "$cmd" "$host:neuro-i$i/phase15/cache/jac/" phase15/cache/jac/ || rc=1;;
 esac
done
exit ${rc:-0}
