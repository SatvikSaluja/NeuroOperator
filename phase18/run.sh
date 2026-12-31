#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
mkdir -p phase18/cache
exec 8>phase18/cache/run.lock
flock -n 8
case "${1:-verify}" in
verify)
    sha256sum --quiet -c phase18/weights.sha256
    "$ML" phase18/verify.py
    "$ML" phase18/figure.py
    exit ;;
replay|retrain) ;;
*) echo 'Usage: bash phase18/run.sh [verify|replay|retrain]'; exit 2 ;;
esac
export PYTHONPATH="phase14/cache/efel:$PYTHONPATH"
"$ML" -c 'import scipy,sklearn,torch,efel,pandas; assert efel.__version__=="5.7.34"'
"$SIM" -c 'import hnn_core,neuron,h5py'
if ! test -d phase18/cache/extras/cma; then
    "$ML" -m pip install --no-deps --target phase18/cache/extras cma==4.4.0
fi
if [[ "$1" == replay ]];then
    sha256sum --quiet -c phase18/weights.sha256
    for p in phase18/weights/*.pt;do
        dest="phase18/cache/${p##*/}"
        if [[ -e "$dest" ]]; then cmp "$p" "$dest";else cp "$p" "$dest";fi
    done
fi
"$SIM" phase18/restore.py
bash phase18/start.sh
bash phase18/second.sh
g++ -O3 -fPIC -shared phase18/hh.cpp -o phase18/cache/hh.so
for name in hh optimize;do "$ML" "phase18/$name.py";done
"$ML" phase18/neural.py train
"$ML" phase18/neural.py phase16
"$ML" phase18/reliability.py lock
for group in fresh shift historical;do "$SIM" phase18/fresh.py "$group";done
bash phase18/confirm.sh
for group in historical shift;do bash phase18/transfer.sh "$group";done
"$SIM" phase18/native.py collect
"$ML" phase18/native.py summarize
for name in events conductance acquire diagnostics precision;do "$ML" "phase18/$name.py";done
"$ML" phase18/diagnostics.py shift
bash phase18/mechanism.sh
bash phase18/long.sh
bash phase18/range.sh
"$ML" phase18/aggregate.py
"$ML" phase18/cohorts.py
"$ML" phase18/verify.py --cache
"$ML" phase18/figure.py
