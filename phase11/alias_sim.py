import os
from grid import solve,Path,np
rep=os.getenv("REPLICATE")
prefix=rep+"-" if rep else ""
for i in range(65000,65064) if rep else (range(64000,64064) if os.getenv("PHASE_OFFSET") else range(63000,63016)):
 f=Path(f"phase11/cache/alias-{prefix}{i}.npz")
 if f.exists():continue
 rng=np.random.default_rng(i);p=rng.uniform(.85,1.15,4)
 x=np.zeros((2,3,1024));x[0,0,128:896]=rng.uniform(.15,1.2)+rng.normal(0,.22,768)
 for ch,n in [(1,7),(2,5)]:
  ix=rng.choice(np.arange(16,112),n,replace=False)*8+rng.integers(0,8,n)
  x[1,ch,ix]=ch*rng.uniform(.002,.012,n)
 z=x.reshape(2,3,128,8).sum(-1);z[:,0]/=8
 snap=np.zeros_like(x);snap[:,0]=np.repeat(z[:,0],8,1);snap[:,1:,::8]=z[:,1:]
 np.testing.assert_allclose(x.reshape(2,3,128,8).sum(-1),snap.reshape(2,3,128,8).sum(-1))
 y,_=solve(np.concatenate([x,snap]),p,16,.0125)
 with f.with_suffix('.tmp').open('wb') as out:np.savez_compressed(out,x=x,z=z,p=p,y=y[:2,7::8],snapped=y[2:,7::8])
 f.with_suffix('.tmp').replace(f)
