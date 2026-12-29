"""Accept only complete, allocated numeric Dell records. Never read remote pickle."""
import os
from budget_audit import inspect
from pathlib import Path
import numpy as np
root=Path('phase14/cache/fit')
i3=os.getenv('FROM_I3')=='1'
folder='incoming-i3' if i3 else 'incoming'
for f in sorted((root/folder).glob('*.npz')):
    target=root/'jobs'/f.name
    if target.exists(): continue
    n,t,i,a=f.stem.split('-')
    assert t in ['10','30']
    if i3: assert n=='8' and 8<=int(i)<32
    else: assert n=='1' and 0<=int(i)<32
    assert a in ['abc','hybrid','cma','grad','evo','bo']
    with np.load(f,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['truth'],np.random.default_rng(143000+int(i)).random(int(t)))
        assert z['y'].shape==(2,128) and np.isfinite(z['y']).all()
        for k in ['60','300','900','3600']:
            assert z[k].shape==(2,128) and np.isfinite(z[k]).all()
            assert z[k+'_estimate'].shape==(int(t),) and np.isfinite(z[k+'_estimate']).all()
        times=inspect(z)
    for b,v in times.items():
        if v>b:
            print('CPU deviation', f.name, b, v, flush=True)
    try:
        os.link(f,target)
    except FileExistsError:
        if not target.samefile(f):raise
    else:
        print('accepted',f.name,flush=True)
