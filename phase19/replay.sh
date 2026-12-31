#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
ML=$(realpath -s "$ML")
SIM=$(realpath -s "$SIM")
src=$PWD
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive HEAD phase18 phase19 | tar -x -C "$tmp"
cd "$tmp"
sha256sum --quiet -c phase19/hashes.txt
mkdir -p phase19/cache phase18/cache
cp phase19/weights/*.pt phase19/cache/
ln -s "$src/phase19/cache/external" phase19/cache/external
g++ -O3 -shared -fPIC phase18/point.cpp -o phase18/cache/point.so
"$SIM" phase19/native19.py replicate
"$ML" phase19/human.py replicate
"$ML" phase19/secondary.py replicate
"$ML" - "$src" <<'PY'
import pandas as pd,sys
for name in ['scores','paired','native','summary','risk','uq','secondary']:
 p='phase19/replicate_'+name+'.csv'
 a=pd.read_csv(p)
 pd.testing.assert_frame_equal(a,pd.read_csv(sys.argv[1]+'/'+p),rtol=0,atol=1e-6)
 print(name,len(a),'rows match')
PY
