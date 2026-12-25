import os
import numpy as np,sys,datetime
kind=int(sys.argv.pop())
from horizon_sim import sim,Cell,trajectory,guard,Path
def main():
 h=sim.h
 sim.T=128
 typ=kind
 c=Cell(typ%2,['L2','L5'][typ//2])
 vec=h.Vector().record(c.s._ref_v)
 out=Path('phase10/cache/grid');out.mkdir(exist_ok=True)
 ranges=[(41000,512),(42000,64),(43000,128)] if os.getenv('MATCHED') else [(31000,12),(32000,64),(33000,24)]
 if os.getenv("EXPAND"):ranges=[(51000,4096)]
 for base,n in ranges:
  errors=[]
  for i in range(base,base+n):
   if os.getenv("EXPAND") and (i-base)%int(os.getenv("PARTS","1"))!=int(os.getenv("PART","0")):continue
   guard()
   if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime(2026,12,31,20,tzinfo=datetime.timezone.utc):raise SystemExit()
   file=out/f'{typ}-{i}.npz'
   if not file.exists():
    p=np.random.default_rng(i).uniform(.85,1.15,4)
    x=np.stack([trajectory(np.random.default_rng([i,k]),fam)[:,:128] for k,fam in enumerate(['step','ramp','noise','synaptic'])])
    y=[]
    for row in x:
     ref=sim.solve([c],row[None],p[None])[0][0]
     v=np.array(vec)
     z=np.interp(np.arange(1,1025)/16,np.arange(len(v))*h.dt,v)
     np.testing.assert_allclose(z[7::8],ref,atol=1e-6)
     y.append(z)
    with file.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,x=x,y=y,p=p)
    file.with_suffix('.tmp').replace(file)
   if base>=41000:continue
   with np.load(file) as d:errors.extend(np.sqrt(((d['y']+65)**2).mean(1)))
  print(typ,base,h.dt,4*n,flush=True)
  if base==31000:assert np.mean(errors)<100
if __name__=='__main__':main()
