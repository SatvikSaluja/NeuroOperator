from grid_fit import *
from itertools import chain
files=sorted(C.glob('*.csv'))
rows=list(chain.from_iterable(list(csv.DictReader(f.open())) for f in files))
if not rows:raise SystemExit('no completed runs')
with open('phase10/grid_scores.csv','w') as f:
 w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
for arm in ['gru','multi','local','spectral']:
 for h in [-1,4,0,2]:
  for k in [2,8]:
   a=[r for r in rows if r['arm']==arm and int(r['held'])==h and int(r['kHz'])==k and r['decoder']=='latent']
   if a:print(arm,h,k,len(set(r['seed'] for r in a)),np.round(np.mean([[float(r[j]) for j in ['rmse','relative','f1_1ms','f1_halfms']] for r in a],0),4))
x,y,t=data(33000,24)
def errors(arm,h,k):
 ix=(t>=0 if h==-1 else t%2==1 if h==4 else t==h)
 pred=[]
 for s in [11,29,67]:
  key=C/f'{arm}-{s}-{h}.pt'
  if not key.with_suffix('.csv').exists():return
  m=Model(arm);m.load_state_dict(torch.load(key,weights_only=True)[2])
  with torch.no_grad():v=m(x[ix],k).numpy()*30-65
  b=y[ix,16//k-1::16//k].numpy();e=v-b
  pred.append(np.stack([np.sqrt((e**2).mean(1)),e.std(1)/b.std(1)]).reshape(2,-1,24,4).mean((1,3)))
 return np.mean(pred,0)
with open('phase10/grid_intervals.csv','w') as f:
 w=csv.writer(f);w.writerow(['held','kHz','contrast','metric','mean','low','high'])
 for h in [-1,4,0,1,2,3]:
  for k in [2,8]:
   a,b=errors('multi',h,k),errors('gru',h,k)
   if a is None or b is None:continue
   ix=t>=0 if h==-1 else t%2==1 if h==4 else t==h
   target=y[ix,16//k-1::16//k].numpy()
   rest=np.sqrt(((target+65)**2).mean(1)).reshape(-1,24,4).mean((0,2))
   for label,d in [('multi-gru',a-b),('multi-rest',a-np.stack([rest,np.ones(24)]))]:
    for name,v in zip(['rmse','relative'],d):
     ci=np.quantile(np.random.default_rng(51).choice(v,(5000,24)).mean(1),[.025,.975])
     w.writerow([h,k,label,name,v.mean(),*ci])
