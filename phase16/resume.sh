#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"/..
if [[ ! -f phase16/cache/JADAI/checkpoints/location-finding/lf-q30.ckpt ]];then
 d=phase16/cache/JADAI
 if [[ ! -d "$d/.git" ]];then git clone --filter=blob:none --sparse https://github.com/bayesflow-org/JADAI "$d";fi
 git -C "$d" checkout --detach 399da65a7c2dfaf30d6e9be42ac542eff9000a7e
 git -C "$d" sparse-checkout set src checkpoints/location-finding
fi
if [[ ${1:-} == distributed ]];then bash phase16/network.sh start || echo "Remote incomplete, checking recovery services"
 bash phase16/network.sh watch || echo "Remote unavailable. Retry distributed resume after reconnecting."
fi
for unit in watch after amend;do
 script=$unit
 if [[ $unit == watch ]];then script=recover;fi
 if ! systemctl --user is-active --quiet "${unit}16";then
    systemd-run --user --collect --unit="${unit}16" --working-directory="$PWD" -p RuntimeMaxSec=360000 bash phase16/"$script".sh
 fi
done
