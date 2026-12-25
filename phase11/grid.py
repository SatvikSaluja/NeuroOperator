import sys,os,datetime,time
sys.path.insert(0,'phase10')
from horizon_sim import sim,Cell,np,guard,trajectory,Path
h=sim.h
ratio=float(os.getenv('RATIO','1'))
typ=int(os.getenv('REPLICATE','2'))
cell=Cell(typ%2,'L5' if typ==2 else 'L2')
if ratio!=1:
 sec=cell.c._nrn_sections['apical_trunk']
 original=sec.L;sec.L*=ratio
 assert abs(sec.L/original-ratio)<1e-5
def solve(x,p,k,dt):
 guard()
 if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime(2026,12,31,20,tzinfo=datetime.timezone.utc):raise SystemExit('cutoff')
 sim.T=64*k;sim.steps=round(1/(k*dt));h.dt=dt
 vec=h.Vector().record(cell.s._ref_v)
 y=[];cost=[]
 for u in x:
  v,t=sim.solve([cell],u[None],p[None])
  y.append(np.interp(np.arange(1,1025)/16,np.arange(len(vec))*dt,np.array(vec)))
  cost.append(t)
  np.testing.assert_allclose(np.array(y[-1])[16//k-1::16//k],v[0],atol=1e-5)
 return np.array(y),cost
if __name__=="__main__":
 for i in range(61000,61016):
  p=np.random.default_rng(i).uniform(.85,1.15,4)
  src=np.stack([trajectory(np.random.default_rng([i,j]),fam)[:,:128] for j,fam in enumerate(['step','ramp','noise','synaptic'])])
  t=np.arange(1024)/16
  for k in ([2,1,4,8,16] if ratio==1 else [2]):
   f=Path(f'phase11/cache/grid-{ratio}-{i}-{k}.npz')
   if f.exists():continue
   x=np.zeros((5,3,64*k));x[:4,0]=np.repeat(src[:,0],8,axis=1).reshape(4,-1,16//k).mean(2)
   x[4,0]=(.6+.45*np.sin(2*np.pi*(.01*t+.002*t*t))).reshape(-1,16//k).mean(1)
   for j in range(128):x[:4,1:,int(j*k/2)]+=src[:,1:,j]
   y,cost=solve(x,p,k,.0125)
   results=dict(x=x,p=p,y=y,cost=cost)
   if k==2 and ratio==1:
    for dt in [.025,.05]:
     u,v=solve(x,p,k,dt);results[str(dt)]=u;results['cost'+str(dt)]=v
   with f.with_suffix('.tmp').open('wb') as z:np.savez_compressed(z,**results)
   f.with_suffix('.tmp').replace(f)
