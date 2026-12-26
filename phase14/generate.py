import sys,os
sys.path.insert(0,'phase10')
from horizon_sim import Cell,sim,np,trajectory,guard,Path
t=int(os.environ['TAG'])
sim.T=128
c=Cell(t%2,['L2','L5'][t//2])
for start,n in [(927000,64),(928000,128),(929000,64)]:
 if t==3 and start==927000:continue
 for i in range(start,start+n):
    guard()
    f=Path(f'phase14/cache/{t}-{i}.npz')
    if f.exists():continue
    p=np.random.default_rng(i).uniform(.85,1.15,4)
    x=np.stack([trajectory(np.random.default_rng([i,j]),fam)[:,:128] for j,fam in enumerate(['step','ramp','noise','synaptic'])])
    y=np.stack([sim.solve([c],u[None],p[None])[0][0] for u in x])
    with f.with_suffix('.tmp').open('wb') as w:np.savez(w,x=x,y=y,p=p)
    f.with_suffix('.tmp').replace(f)
