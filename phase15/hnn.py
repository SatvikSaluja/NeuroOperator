import os,sys,time
from pathlib import Path
sys.path.insert(0,'phase14/fitting')
from physical import Cell,steps,guard,np
c=Cell()
X=steps([.55,1.1,.275,.825,1.375])
out=Path('phase15/cache/jac')
out.mkdir(exist_ok=True,parents=True)
slot=int(os.getenv('PART','0'))
jobs=[]
for d in [20,10,30]:
    for i in range(48):
        if i%8!=slot:continue
        z=np.load(f'phase15/cache/input/{d}-{i}.npz')
        jobs.append((d,i,dict(z)))
for loc in ['truth','default','hybrid','cma','abc']:
 for dt in [.025,.0125]:
  for h in [.001,.0001]:
   for d,i,z in jobs:
    if loc not in z or (loc=='default' and i>=2):continue
    target=out/f'{d}-{i}-{loc}-{dt}-{h}.npz'
    if target.exists():continue
    guard()
    start=time.monotonic()
    c.sim.h.dt=dt
    c.sim.steps=round(.5/dt)
    a=z[loc]
    y=c.solve(a,X)
    if loc=='truth' and i<32 and dt==.025:np.testing.assert_allclose(y[:2],z['y'],rtol=0,atol=1e-5)
    def run(q):
        guard()
        return c.solve(q,X)
    J=np.stack([(run(a+e)-run(a-e))/(2*h) for e in np.eye(d)*h/.3])
    ranges=np.array([])
    if loc=='default' and dt==.025 and h==.001:
        ranges=np.stack([run(a+e)-run(a-e) for e in np.eye(d)*.5])
    assert np.isfinite(J).all()
    scale=np.array([r[0][2] for r in c.params[:d]])
    tmp=target.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,J=J,y=y,a=a,scale=scale,ranges=ranges)
    tmp.replace(target)
    print(target,round(time.monotonic()-start,2),flush=True)
    if os.getenv('PILOT'):sys.exit()
