from physical import *
import json
from time import time
D=C/'diff';D.mkdir(exist_ok=True)
kind=os.environ['MODE']
if kind=='basket':
 sys.path.insert(0,'phase10')
 from horizon_sim import Cell as Basket,sim
 sim.T=128
 c=Basket(1,'L5')
 def solve(a,x):
    q=np.zeros((1,3,128));q[0,0]=x[0]
    return sim.solve([c],q,np.array([[1,1,.85+.3*a[0],.85+.3*a[1]]]))[0][0]
else:
 cell=Cell()
 def solve(a,x):return cell.solve(a,x)[0]
def pair(p,x,h):
 return np.array([[solve(p+s*h*u,x) for s in [-1,1]] for u in np.eye(30)[:10]])
def inputs(i):
 if kind in ['train','pilot']:
    with np.load(C/f'train{i}.npz') as z:return z['p'],z['x'][:1]
 r=np.random.default_rng((146000 if kind=='valid' else 147000)+i)
 return r.random(30),steps([r.uniform(.02,1.4)])
if kind=='pilot':
 errors=[]
 for i in range(8):
    guard();p,x=inputs(i);js=[]
    for h in [.01,.005,.0025]:
        f=D/f'pilot{i}-{h}.npy'
        if not f.exists():
            z=pair(p,x,h)
            with f.with_suffix('.tmp').open('wb') as g:np.save(g,z)
            f.with_suffix('.tmp').replace(f)
        js.append(np.diff(np.load(f),axis=1)/(2*h))
    errors.append([np.linalg.norm(a-js[-1])/np.linalg.norm(js[-1]) for a in js[:2]])
 chosen=.005 if np.median(np.array(errors)[:,1])<.05 else .0025
 (P/'convergence.json').write_text(json.dumps(dict(errors=errors,step=chosen)))
else:
 h=json.load(open(P/'convergence.json'))['step']
 for i in range(256 if kind=='train' else 64):
    guard()
    f=D/f'{kind}{i}.npz'
    if f.exists():continue
    p,x=inputs(i);v=solve(p,x);z=pair(p,x,h)
    with f.with_suffix('.tmp').open('wb') as g:np.savez(g,x=x[0],p=p,v=v,z=z)
    f.with_suffix('.tmp').replace(f)
