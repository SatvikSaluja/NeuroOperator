set -eo pipefail
source env.sh
exec 8>phase17/cache/manager
flock -n 8
while systemctl --user is-active --quiet retry17 || systemctl --user is-active --quiet pilot17;do sleep 10;done
for n in 4 32;do
 if [[ -s phase17/development$n.csv ]];then continue;fi
 bash phase17/run.sh "$n" 2>&1|tee -a phase17/cache/run.log
 "$ML" phase17/report.py "$n"
 if [[ "$n" == 4 ]];then
   journalctl --user -u pilot17 -u retry17 -o cat >phase17/cache/runtime
   cat phase17/cache/runtime phase17/cache/run.log|awk '$2==98 && NF==4{if($3>=600||$4>=2097152)exit 1; a[$1]=1} END{if(length(a)<4)exit 1}'
 fi
done
