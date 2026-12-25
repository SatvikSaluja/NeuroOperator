"""Generate full-length single-cell event blocks for the preregistered horizons."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'phase8')
from generate import Cell,sim,guard as old_guard

T=1024;sim.T=T
OUT=Path('phase10/cache/horizon');OUT.mkdir(parents=True,exist_ok=True)
def guard():
 old_guard()
 if Path('phase10/STOP').exists():raise SystemExit('STOP')
 for bat in Path('/sys/class/power_supply').glob('BAT*/capacity'):
  if int(bat.read_text())<35 and (bat.parent/'status').read_text().strip()=='Discharging':raise SystemExit('battery reserve')
def trajectory(rng,family):
 x=np.zeros((3,T));block=128
 for start in range(0,T,block):
  lo=start+int(rng.integers(8,32));hi=min(T,start+int(rng.integers(72,120)))
  amp=rng.uniform(.08,1.4)
  if family=='step':x[0,lo:hi]=amp
  elif family=='ramp':x[0,lo:hi]=np.linspace(.08*amp,amp,hi-lo)
  elif family=='noise':x[0,lo:hi]=np.maximum(0,amp+rng.normal(0,.22*amp,hi-lo))
  elif family=='synaptic':
   for ch,n,g in [(1,7,1),(2,5,2)]:
    ix=np.sort(rng.choice(np.arange(lo,hi),n,replace=False));x[ch,ix]=rng.uniform(.002,.012,n)*g
 return x
def one(split,i,cell):
 seed=(10101 if split=='train' else 20202)+i
 rng=np.random.default_rng(seed);p=rng.uniform(.85,1.15,4)
 xs=np.stack([trajectory(np.random.default_rng(seed+1000+k),['step','ramp','noise','synaptic'][k]) for k in range(4)])
 y=np.stack([sim.solve([cell],xs[k:k+1],p[None])[0][0] for k in range(4)])
 return dict(x=xs,p=p,y=y)
if __name__=='__main__':
 cell=Cell(0,'L5')
 for split,n in [('train',256),('test',128)]:
  for i in range(n):
   guard();f=OUT/f'{split}-{i:04}.npz'
   if f.exists():continue
   d=one(split,i,cell)
   tmp=f.with_suffix('.tmp')
   with open(tmp,'wb') as z:np.savez_compressed(z,**d)
   tmp.replace(f)
   if i%16==0:print(split,i,flush=True)
  print(split,'complete',n,flush=True)
