#!/bin/bash
# Isolate regenerated outputs from the published tables and local training cache.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export SIM=$(realpath -s "$SIM") ML=$(realpath -s "$ML")
root=$PWD
work=$root/phase8/cache/depth-reproduction
mkdir -p "$work"/{phase6,phase7,phase8}
sha256sum -c phase8/locked_inputs.sha256
unzip -oq phase8/locked_inputs.zip -d "$work"
cp phase6/*.py "$work/phase6/"
cp phase7/*.py "$work/phase7/"
cp phase8/{*.py,design.json,frozen.sha256,replicate.sh,depth.sh} "$work/phase8/"
cp env.sh "$work/"
ln -sfn "$root/.local" "$work/.local"
cd "$work"
bash phase8/replicate.sh
bash phase8/depth.sh
"$ML" phase8/check_depth.py
"$ML" - "$root" <<'PY'
import csv,sys,math
from pathlib import Path
for name in ['replica_pairs','replica_scores','depth_pairs','depth_scores']:
    path = Path('phase8',name+'.csv')
    def read(p):
        with p.open() as f:
            return list(csv.DictReader(f))
    a,b = read(path),read(Path(sys.argv[1])/path)
    assert len(a)==len(b)
    for x,y in zip(a,b):
        assert x.keys()==y.keys()
        for k in x:
            if k!='seconds' and x[k]!=y[k]:
                assert math.isclose(float(x[k]),float(y[k]),abs_tol=1e-6), (name,k,x[k],y[k])
    print(name,'matches excluding runtime')
PY
