import sys,os,json,time,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,'phase13')
from bench import features,model
from train import torch
sys.path.append(os.environ['SIM_SITE'])
from horizon_sim import Cell,sim
from stats12 import stats
torch.set_num_threads(1)
torch.set_grad_enabled(False)
P=Path('phase14/controls')
C=Path('phase14/cache/control')
C.mkdir(exist_ok=True)
seeds=[11,29,67]
models={s:model(s) for s in seeds}
sim.T=128
x=np.zeros((2,3,128));x[:,0,16:112]=np.array([.55,1.1])[:,None]
h=sim.h
cv=h.CVode()
settings=['0.025','0.03125',str(1/24),'0.05','0.1','cv0.001','cv0.00001']
def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.replace(path)
def truth(kind,i):
    rng=np.random.default_rng(dict(long=915000,outside=925000,basket=926000,cal=165000,speed=164000)[kind]+i)
    if kind=='outside':
        return np.where(rng.random(2)<.5,rng.uniform(.75,.84,2),rng.uniform(1.16,1.25,2))
    return rng.uniform(*((.75,1.25) if kind=='speed' else (.85,1.15)),2)
def score(v,y):
    r,l,d,a,b=stats(v,y,np.zeros(2))[0]
    return dict(rmse=float(r),relative=float(l),F1=float(a/d) if d else None,F05=float(b/d) if d else None)
class Engine:
    def __init__(self,kind):
        self.tag=3 if kind=='basket' else 2
        self.cells=[Cell(i+self.tag%2,'L5') for i in (0,2)]
    def run(self,a,k='0.025'):
        p=np.tile(np.r_[1.,1.,a],(2,1))
        if k in seeds:return models[k](features(x,p,self.tag)).numpy()*30-65
        variable=k.startswith('cv')
        cv.active(int(variable))
        if not variable:
            h.dt=float(k);sim.steps=round(.5/h.dt)
            return sim.solve(self.cells,x,p)[0]
        cv.atol(float(k[2:]))
        for c in self.cells:
            c.s.hh2.gnabar,c.s.hh2.gkbar=c.g*a
            c.cl.amp=0
        h.finitialize(-65)
        v=np.empty((2,128))
        for j in range(128):
            if j in (16,112):
                for c,u in zip(self.cells,x[:,0,j]):c.cl.amp=u
                cv.re_init()
            cv.solve((j+1)*.5)
            v[:,j]=[c.s.v for c in self.cells]
        return v
