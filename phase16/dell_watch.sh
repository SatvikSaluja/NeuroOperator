#!/usr/bin/env bash
# On a provisioned Dell. Never duplicate an active slot or retry an unrelated solver error.
set -eu
start=$1
end=$((start+8))
exec 8>phase16/cache/ac-watch.lock
flock -n 8
attempts=0
while (( $(date +%s)<1800316800 )) && [[ ! -e phase16/STOP ]];do
 if systemctl --user is-active --quiet node16;then sleep 45;continue;fi
 missing=0
 for ((j=start;j<end;j++));do
   for ((i=j;i<384;i+=20));do
     if [[ ! -s phase16/cache/hnn-$i.npz ]];then missing=$((missing+1));fi
   done
 done
 (( missing > 0 )) || exit 0
 if grep -qs Discharging /sys/class/power_supply/BAT*/status;then sleep 45;continue;fi
 if (( attempts >= 10 ));then echo 'Retry cap reached';exit 75;fi
 attempts=$((attempts+1))
 echo "Resuming $missing profiles on AC"
 systemd-run --user --collect --unit=node16 --working-directory="$PWD" -p Nice=10 -p MemoryMax=1900M -p RuntimeMaxSec=360000 bash phase16/node.sh "$start" 8
 sleep 60
done
