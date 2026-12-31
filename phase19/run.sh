#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
mkdir -p phase19/cache
exec 8>phase19/cache/run.lock
flock -n 8
sha256sum --quiet -c phase19/hashes.txt
case "${1:-verify}" in
    verify) "$ML" phase19/verify.py; "$ML" phase19/figure.py; exit ;;
    replay|retrain) ;;
    *) echo 'Use verify, replay or retrain'; exit 2 ;;
esac
if [[ ! -f phase18/cache/QC_PASS || ! -f phase18/cache/point.so ]];then
    bash phase18/run.sh replay
fi
if [[ "$1" == replay ]];then
    for f in phase19/weights/*.pt; do
        dest="phase19/cache/${f##*/}"
        if [[ -f "$dest" ]];then cmp "$dest" "$f";else cp "$f" "$dest";fi
    done
fi
for k in repeat budget align; do "$ML" "phase19/$k.py";done
"$SIM" phase19/rate.py collect
"$ML" phase19/rate.py summarize
bash phase19/train.sh
"$ML" phase19/test19.py
"$ML" phase19/repeat_model.py
bash phase19/windows.sh
"$ML" phase19/uncertain.py
bash phase19/download.sh
for scope in replicate external;do "$ML" phase19/human.py "$scope";done
"$ML" phase19/secondary.py evaluation replicate external
"$ML" phase19/seeds.py evaluation replicate external
"$ML" phase19/ledger.py
"$ML" phase19/verify.py
"$ML" phase19/figure.py
