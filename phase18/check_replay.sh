#!/usr/bin/env bash
set -eo pipefail
source env.sh
ML=$(realpath -s "$ML")
src=$PWD
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive HEAD phase18 | tar -x -C "$tmp"
cd "$tmp"
mkdir -p phase18/cache
cp phase18/weights/*.pt phase18/cache/
ln -s "$src"/phase18/cache/cell*.npz phase18/cache/
test -s "$src/phase18/cache/QC_PASS"
cp "$src/phase18/cache/QC_PASS" phase18/cache/
sha256sum --quiet -c phase18/weights.sha256
g++ -O3 -shared -fPIC phase18/point.cpp -o phase18/cache/point.so
mv phase18/neural_fresh_scores.csv original.csv
"$ML" phase18/neural.py fresh
"$ML" phase18/verify.py --cache
"$ML" - <<'PY'
import pandas as pd
a=pd.read_csv("original.csv")
b=pd.read_csv("phase18/neural_fresh_scores.csv")
pd.testing.assert_frame_equal(a,b,rtol=0,atol=1e-6)
print(len(b),'rows from saved weights match within absolute tolerance 1e-6')
PY
