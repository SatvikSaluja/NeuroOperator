import sys,datetime
sys.path.insert(0,'phase10')
from horizon_sim import sim,guard,trajectory,Path,np,Cell
from stress_data import graph
sim.T=128
cells=[Cell(j) for j in range(16)]
for i in range(62000,62016):
 guard()
 if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime(2026,12,31,20,tzinfo=datetime.timezone.utc):raise SystemExit()
 f=Path(f'phase11/cache/circuit-{i}.npz')
 if f.exists():continue
 x=np.stack([trajectory(np.random.default_rng([i,j]),['step','ramp','noise','synaptic'][(i+j)%4])[:,:128] for j in range(16)])
 p=np.random.default_rng(i).uniform(.85,1.15,(16,4))
 ring=np.zeros((16,16))
 for j in range(16):ring[j,(j+1)%16]=sim.cfg['coupling'][j%2]
 adj=np.stack([ring*0,ring,graph(i,'pair',16)])
 y=np.stack([sim.solve(cells,x,p,True,edges=a)[0] for a in adj])
 with f.with_suffix('.tmp').open('wb') as z:np.savez_compressed(z,x=x,p=p,y=y,adj=adj)
 f.with_suffix('.tmp').replace(f)
