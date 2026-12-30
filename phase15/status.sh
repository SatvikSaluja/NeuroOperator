#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"/..
date -u
for unit in middle adapt data train policydata policies optimizer predict finalize collect stress allen;do
 echo "$unit $(systemctl --user is-active "${unit}15" || true)"
done
for pat in '*.pt' '*.policy' 'pred-*.npz' 'hnn-train[0-9]*.npz' 'hnn-*-*-*.npz' 'policy-hnn-*.npz' 'jac/*.npz' 'opt-*.csv' 'stress*.npz';do
 echo "$pat $(find phase15/cache -path "phase15/cache/$pat"|wc -l)"
done
if [[ ${1:-} == remote ]];then
 for i in 3 5;do
   ip=207; [[ $i == 5 ]] && ip=168
   ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -i ~/.ssh/neurooperator_i$i -p2222 satvik@192.168.29.$ip "echo i$i;systemctl --user is-active jac15 jac15extra;ls neuro-i$i/phase15/cache/jac/*.npz|wc -l" || echo offline
 done
fi
