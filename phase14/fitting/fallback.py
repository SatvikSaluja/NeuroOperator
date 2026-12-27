from net import *
from report import metrics,ci,save
import json
torch.set_grad_enabled(False)
shift=os.getenv('SHIFT','cal')
threshold=P/'threshold.json'
if shift!='cal':
 import subprocess
 subprocess.run(['git','ls-files','--error-unmatch',str(threshold)],check=True)
 cutoff=json.load(open(threshold))['threshold']
elif threshold.exists():raise SystemExit('already calibrated')
models=[]
for k in ['base','aux29','aux67']:
 m=Net()
 j,w,_=torch.load(C/(k+'.pt'),weights_only=False)
 assert j==30000
 m.load_state_dict(w);models.append(m.eval())
train=[]
for j in range(1024):
 with np.load(C/f'train{j}.npz') as z:
    train.extend([np.r_[z['p'],a.max()/1.4] for a in z['x']])
train=np.array(train)
if shift=='basket':
 sys.path.append(os.environ['SIM_SITE']);sys.path.insert(0,'phase10')
 from horizon_sim import Cell as B,sim
 sim.T=128
 c=B(1,'L5')
 def solve(p,x):
    q=np.zeros((1,3,128));q[0,0]=x[0]
    return sim.solve([c],q,np.array([[1,1,*list(.85+.3*p[:2])]]))[0]
else:solve=Cell().solve
def score(p,x):
 v=np.stack([m(torch.FloatTensor(p[None]),torch.FloatTensor(x)).numpy()*30-65 for m in models])
 s=v.std(0).mean()/5+np.linalg.norm(train-np.r_[p,x.max()/1.4],axis=1).min()/np.sqrt(31)+np.exp(-np.min(abs(v[0]))/5)+abs(x.shape[1]/128-1)
 return v[0],float(s)
rows=[]
cases=json.load(open(P/'sweeps.json')) if shift=='real' else range(128 if shift=='cal' else 64)
for i in range(-1,len(cases)):
 guard()
 r=np.random.default_rng((144000 if shift=='cal' else 145000)+i)
 p=r.random(30);x=steps([r.uniform(.02,1.4)])
 if shift in ('256','512'):x=np.tile(x,(1,int(shift)//64))
 if shift=='triangle':x[:,16:112]*=1-abs(np.linspace(-1,1,96))
 if shift=='real':
    p[:]=.5
    with np.load(C/f"{cases[i]['cell']}.npz") as z:x,y=z['x'][2:3],z['y'][2:3]
 def offset(v):
    return v-v[:,:16].mean()+y[:,:16].mean() if shift=='real' else v
 t=time.process_time();u=offset(solve(p,x));phys=time.process_time()-t
 if shift!='real':y=u
 t=time.process_time();v,s=score(p,x);v=offset(v);ens=time.process_time()-t
 t=time.process_time();solo=offset(models[0](torch.FloatTensor(p[None]),torch.FloatTensor(x)).numpy()*30-65);fast=time.process_time()-t
 if i<0:continue
 call=shift!='cal' and s>cutoff
 for arm,a,sec,use in [('never',solo,fast,0),('always',u,phys,1),('policy',u if call else v,ens+call*phys,int(call))]:
    if shift=='cal' and arm!='never':continue
    rm,rel,h,d,g,_=metrics(a,y)
    rows.append(dict(cell=i,arm=arm,risk=s,rmse=rm,relative=rel,hits=h,den=d,half=g,covered=int(rm<=5),cpu_s=sec,calls=use))
save(shift+'_cases.csv',rows)
if shift=='cal':
 allowed=[q for q in [-1]+sorted({a['risk'] for a in rows})+[1e99] if (1+sum(a['risk']<=q and not a['covered'] for a in rows))/129<=.10]
 threshold.write_text(json.dumps(dict(threshold=max(allowed),n=128,alpha=.1,rmse_mV=5)))
else:
 summary=[];pairs=[]
 def arr(a,k):return np.array([v[k] for v in rows if v['arm']==a])
 for a in ['always','never','policy']:
    den=sum(arr(a,'den'))
    row=dict(arm=a,F1=sum(arr(a,'hits'))/den if den else None,F05=sum(arr(a,'half'))/den if den else None)
    for k in ['rmse','relative','covered','cpu_s','calls']:
        row[k]=arr(a,k).mean()
        if a!='policy':
            d=arr('policy',k)-arr(a,k)
            lo,hi=ci(d)
            pairs.append(dict(vs=a,metric=k,delta=d.mean(),low=lo,high=hi))
    summary.append(row)
 save(shift+'_metrics.csv',summary);save(shift+'_pairs.csv',pairs)
