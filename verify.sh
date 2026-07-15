#!/usr/bin/env bash
set -eu
source env.sh
"$SIM" - <<'PY'
from simulate import *
elapsed=[]
for i in range(9):
    f=np.load(f'data/id_{i}.npz')
    result=simulate(*f['params'])
    np.testing.assert_array_equal(result['y'],f['y'])
    np.testing.assert_array_equal(result['spikes'],f['spikes'])
    if i: elapsed.append(result['seconds'])
print('HNN warm median',np.median(elapsed), 'times',elapsed)
PY
"$ML" benchmark.py
"$ML" - <<'PY'
import tempfile
import train as tr
from pathlib import Path
_,_,info=tr.restore('fno',11)
old=tr.torch.load('out/fno11.pt',weights_only=True)
with tempfile.TemporaryDirectory() as tmp:
    tr.O=Path(tmp)
    tr.fit('fno',11,tr.load(True))
    fresh=tr.torch.load(tr.O/'fno11.pt',weights_only=True)
    assert all(tr.torch.equal(v,fresh['state'][k]) for k,v in old['state'].items())
    assert old['history']==fresh['history']
    print('Seed 11 FNO history and weights matched exactly')
PY
