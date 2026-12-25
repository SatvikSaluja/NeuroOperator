from human import *
def combine(prefix,name):
 rows=[r for f in sorted(C.glob(prefix+'*.csv')) for r in csv.DictReader(f.open())]
 if rows:save(Path('phase11/'+name+'.csv'),rows)
 return rows
def per(v,y):
 e=v-y
 return np.stack([np.sqrt((e**2).mean(-1)),e.std(-1)/y.std(-1)])
def pair(label,d):
 ix=np.random.default_rng(51).integers(d.shape[1],size=(5000,d.shape[1]))
 for name,v in zip(['rmse','relative'],d):
  lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
  yield dict(contrast=label,metric=name,change=v.mean(),low=lo,high=hi)
def summary():
 res=[]
 runs=[r for f in sorted(C.glob('*.csv')) if not f.name.startswith('human') for r in csv.DictReader(f.open())]
 if runs:save(Path('phase11/learning.csv'),runs)
 a=combine('human','adaptation')
 if a:
  x,_,y,_=stack(list(val.values()),1)
  idx=np.cumsum([len(r[0]) for r in val.values()])[:-1]
  def donor(v):return np.stack([r.mean(1) for r in np.split(per(v,y),idx,axis=1)],1)
  for n in (1,4,16):
   for arm in ['rest','proxy']:
    diffs=[]
    for r in a:
     if int(r['n'])!=n or r['arm']!=arm:continue
     d,s=r['draw'],r['seed']
     ck=P/f'cache/models/eligible-pretrained-n{n}-d{d}-s{s}.pt'
     m=load('adapt',int(s),True);m.load_state_dict(torch.load(ck,weights_only=False)['model'])
     with torch.no_grad():v=forward(m,'adapt',(x,None,None,None))[0].numpy()*30-65
     with np.load(C/f'human-{arm}-{n}-{d}-{s}.npz') as z:diffs.append(donor(z['v'])-donor(v))
    if diffs:res.extend(pair(f'{arm}-pretrained N{n} fits{len(diffs)}',np.mean(diffs,0)))
 for arm in ['w96','w128','w192','deriv','spike','residual','exp','linear','raw','distill']:
  for j in [300,1800,7200]:
   diffs=[]
   for s in [11,29,67]:
    f=C/f'{arm}-{s}-512-7200-{j}.npz'
    if not f.exists():continue
    with np.load(f) as a,np.load(C/f'w60-{s}-512-7200-{j}.npz') as b:
     diffs.append((per(a['v'],a['b'])-per(b['v'],b['b'])).reshape(2,3,64,4).mean((1,3)))
   if diffs:res.extend(pair(f'{arm}-w60 step{j} seeds{len(diffs)}',np.mean(diffs,0)))
 if res:save(Path('phase11/pairs.csv'),res)
if __name__=='__main__':summary()
