#!/usr/bin/env bash
cd "$(dirname "$0")"/..
date -u
cat /sys/class/power_supply/BAT*/{status,capacity} 2>/dev/null
for service in amend correct reserve band cert feedback closed continuous masked watch after node sync design rank budget reliable allen mouse horizon dad external step;do
 printf '%s ' "$service";systemctl --user is-active "${service}16"
done
for pat in 'band-*.pt' 'cert-*.npz' 'closed-*.csv' 'reserve-*.csv' 'feedback-*.csv' 'masked-*.csv' 'continuous-*.npz' 'continuous-*.pt' 'hnn-*.npz' 'part*.npz' 'rank-*.csv' 'allen*.npz' 'choices-*.csv';do
 echo "$pat $(find phase16/cache -name "$pat"|wc -l)"
done
if [[ ${1:-} == remote ]];then bash phase16/network.sh status;fi
