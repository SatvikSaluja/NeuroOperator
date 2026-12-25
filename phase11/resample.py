from transfer import *
from report import per,pair
rows=[];ci=[]
for k in (1,2,4,8,16):
 guard()
 d=readgrid(1.,k);x=d['x'];p=d['p'];b=d['y'][:,7::8]
 z=np.zeros((len(x),3,128))
 z[:,0]=np.repeat(x[:,0],16//k,1).reshape(len(x),128,8).mean(2)
 for j in range(64*k):z[:,1:,2*j//k]+=x[:,1:,j]
 np.testing.assert_allclose(x[:,1:].sum(-1),z[:,1:].sum(-1))
 diffs=[]
 for seed in [11,29,67]:
  m=model('wide');m.load_state_dict(torch.load(f'phase10/cache/matched/{seed}-wide.pt',weights_only=False)[2])
  errors=[]
  for name,a,h in [('native',x,k),('converted',z,2)]:
   u=inputs(a,p,h)
   with torch.no_grad():v=m.head(m.state(m.embed(u).transpose(1,2))[0]).squeeze(-1).numpy()*30-65
   v=interpolate(v,h,2)
   rm,rel,f1,half=score(v,b,2)
   rows.append(dict(kHz=k,seed=seed,mode=name,rmse=rm,relative=rel,F1=f1,F05=half))
   errors.append(per(v,b).reshape(2,16,5).mean(-1))
  diffs.append(errors[1]-errors[0])
 ci.extend(pair(str(k),np.mean(diffs,0)))
save(Path('phase11/resample.csv'),rows);save(Path('phase11/resample_pairs.csv'),ci)
