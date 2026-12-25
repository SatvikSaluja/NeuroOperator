from transfer import *
from report import per,pair
ds=[]
for i in range(63000,63016):
 with np.load(C/f'alias-{i}.npz') as d:ds.append(dict(d))
x,z,p,y,b=[np.concatenate([d[k] if k!='p' else np.repeat(d[k][None],2,0) for d in ds]) for k in ['x','z','p','y','snapped']]
rows=[];ci=[]
for j,fam in enumerate(['noise','events']):
 ix=slice(j,None,2)
 ci.extend(pair(fam,per(b[ix],y[ix])))
 for seed in [11,29,67]:
  guard();m=model('wide');m.load_state_dict(torch.load(f'phase10/cache/matched/{seed}-wide.pt',weights_only=False)[2])
  for label,u,k in [('converted',z,2),('native',x,16),('snapped_solver',None,0)]:
   if k:
    with torch.no_grad():v=m.head(m.state(m.embed(inputs(u[ix],p[ix],k)).transpose(1,2))[0]).squeeze(-1).numpy()*30-65
    v=interpolate(v,k,2)
   elif seed==11:v=b[ix]
   else:continue
   rm,rel,f1,half=score(v,y[ix],2)
   rows.append(dict(family=fam,model=label,seed=seed if k else 'fixed',rmse=rm,relative=rel,F1=f1,F05=half))
save(Path('phase11/alias.csv'),rows);save(Path('phase11/alias_intervals.csv'),ci)
