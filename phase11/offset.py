from transfer import *
from matched import predict
from report import per
guard()
rep=os.getenv("REPLICATE")
prefix="type"+rep+"-" if rep else ""
ds=[]
for i in (range(65000,65064) if rep else range(64000,64064)):
 with np.load(C/("alias-"+(rep+"-" if rep else "")+str(i)+".npz")) as d:ds.append(dict(d))
x,z,p,y,b=[np.concatenate([d[k] if k!='p' else np.repeat(d[k][None],2,0) for d in ds]) for k in ['x','z','p','y','snapped']]
u={'left':inputs(z,p,2),'exact':inputs(x,p,16)[:,:,::8].clone()}
u['exact'][:,[0,7]]=u['left'][:,[0,7]]
for mode in ('nearest','fractional'):
 a=z.copy();a[:,1:]=0
 for i,ch,t in zip(*np.nonzero(x[:,1:])):
  j,r=divmod(t,8)
  w=r/8 if mode=='fractional' else int(r>=4)
  a[i,ch+1,j]+=x[i,ch+1,t]*(1-w)
  a[i,ch+1,j+1]+=x[i,ch+1,t]*w
 np.testing.assert_allclose(a[:,1:].sum(-1),z[:,1:].sum(-1))
 if mode=='fractional':np.testing.assert_allclose(a[:,1:]@np.arange(128),x[:,1:]@(np.arange(1024)/8))
 u[mode]=inputs(a,p,2)
if rep:
 for f in u.values():f[:,10]=0;f[:,8+int(rep)]=1
rows=[];diff=[];floor=[]
for j,fam in enumerate(['noise','events']):
 ix=slice(j,None,2);ref=y[ix]
 floor.append(dict(family=fam,mixture_rms=np.sqrt(((ref-b[ix])**2).mean())/2))
 errors={a:[] for a in u}
 for seed in [11,29,67]:
  m=model('wide');m.load_state_dict(torch.load(f'phase10/cache/matched/{seed}-wide.pt',weights_only=False)[2])
  for mode in [*u,'solver']:
   if mode=='solver':
    if seed!=11:continue
    v=b[ix]
   else:
    v=predict(m,u[mode][ix]);errors[mode].append(per(v,ref))
    np.savez_compressed(C/f'{prefix}offset-{fam}-{mode}-{seed}.npz',v=v,y=ref)
   rm,rel,f1,half=score(v,ref,2)
   rows.append(dict(family=fam,arm=mode,seed=seed if mode!='solver' else 'fixed',rmse=rm,relative=rel,F1=f1,F05=half))
 for mode in ['nearest','fractional','exact']:
  d=np.mean(errors[mode],0)-np.mean(errors['left'],0)
  if j==0:np.testing.assert_allclose(d,0,atol=1e-6)
  for metric,e in zip(['rmse','relative'],d):
   low,high=np.quantile(np.random.default_rng(51).choice(e,(5000,64)).mean(1),[.0125,.9875])
   diff.append(dict(family=fam,arm=mode,metric=metric,change=e.mean(),low=low,high=high))
save(Path(f'phase11/{prefix}offset.csv'),rows);save(Path(f'phase11/{prefix}offset_pairs.csv'),diff);save(Path(f'phase11/{prefix}floor.csv'),floor)
