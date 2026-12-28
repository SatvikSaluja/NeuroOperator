import sys,os,numpy as np
from pathlib import Path
P=Path('phase14/fitting');C=Path('phase14/cache/fit')
C.mkdir(exist_ok=True)
def guard():
 import datetime
 if (os.getenv("I3_FIT") or os.getenv("REQUIRE_AC")) and not any(b.read_text().strip()=="1" for b in Path("/sys/class/power_supply").glob("AC*/online")):raise SystemExit(75)
 if datetime.datetime.now(datetime.timezone.utc).date()>datetime.date(2027,1,18) or (P/'STOP').exists():raise SystemExit(75)
 for b in Path('/sys/class/power_supply').glob('BAT*/capacity'):
    if int(b.read_text())<35 and (b.parent/'status').read_text().strip()=='Discharging':raise SystemExit(75)
class Cell:
 def __init__(self):
    sys.path.insert(0,'phase10')
    if 'SIM_SITE' in os.environ:sys.path.append(os.environ['SIM_SITE'])
    from horizon_sim import Cell,sim
    self.sim=sim;self.c=Cell(0,'L5')
    self.params=[]
    for name in ('soma','apical_trunk','basal_1'):
        sec=self.c.c._nrn_sections[name]
        for key in ('gnabar_hh2','gkbar_hh2','gl_hh2','gbar_km','gbar_ca','gbar_kca','gbar_ar','taur_cad','cm'):
            self.params.append([(seg,key,getattr(seg,key)) for seg in sec])
        key='L' if name=='apical_trunk' else 'Ra'
        self.params.append([(sec,key,getattr(sec,key))])
 def solve(self,a,x):
    p=np.ones(30);p[:len(a)]=.85+.3*np.array(a)
    for coords,u in zip(self.params,p):
        for ob,key,b in coords:setattr(ob,key,b*u)
    self.sim.T=x.shape[1]
    q=np.zeros((1,3,self.sim.T))
    out=[]
    for row in x:
        q[0,0]=row
        out.append(self.sim.solve([self.c],q,np.array([[1,1,p[0],p[1]]]))[0][0])
    return np.stack(out)
def steps(amp):
 x=np.zeros((len(amp),128));x[:,16:112]=np.array(amp)[:,None];return x
if __name__=='__main__':
 cell=Cell()
 if 'PART' not in os.environ:
    x=steps([.55]);cell.sim.T=128
    q=np.zeros((1,3,128));q[0,0]=x[0]
    y=cell.sim.solve([cell.c],q,np.ones((1,4)))[0]
    for a in [.5,.2,.8,.5]:
        v=cell.solve(np.full(30,a),x)
        if a==.5:np.testing.assert_allclose(v,y,atol=1e-5,rtol=0)
    print('center replay max difference',abs(v-y).max())
 else:
    for j in range(int(os.environ['PART']),1024,4):
        guard();f=C/f'train{j}.npz'
        if f.exists():continue
        r=np.random.default_rng(140000+j);p=r.random(30);x=steps(r.uniform(.02,1.4,4))
        y=cell.solve(p,x)
        with f.with_suffix('.tmp').open('wb') as g:np.savez(g,x=x,y=y,p=p)
        f.with_suffix('.tmp').replace(f)
