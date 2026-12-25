from transfer import *
from report import pair,per
@torch.no_grad()
def rollout(m,x,p,adj):
 a=torch.tensor(adj,dtype=torch.float32)
 f=features_long(x.reshape(-1,3,128),p.reshape(-1,4),128)
 tag=F.one_hot(torch.arange(256)%2,4).float()[:,:,None].expand(-1,-1,128)
 f=torch.cat([f,tag],1).reshape(16,16,12,128)
 v=torch.full((16,16,128),-65.);state=None
 z=np.zeros((4,3,128));z[:,1,:4]=np.eye(4)
 impulses=features_long(z,np.ones((4,4)),128)[:,1]
 gains=torch.FloatTensor(p[:,:,:2])
 for t in range(0,128,4):
  u=m.embed(f[:,:,:,t:t+4].reshape(-1,12,4))
  out,state=m.state(u.transpose(1,2),state)
  now=m.head(out).reshape(16,16,4)*30-65
  v[:,:,t:t+4]=now
  if t==124:break
  prev=torch.cat([v[:,:,t-1:t] if t else torch.full_like(now[:,:,:1],-65),now[:,:,:3]],2)
  s=((now>=0)&(prev<0)).float()
  for j in [0,1]:
   w=a[:,j::2].transpose(1,2)@s[:,j::2]
   f[:,:,j+1,t+4:]+=(w*gains[:,:,j,None])@impulses[:,:124-t]
 return v.numpy()
rows=[];ci=[]
ds=[]
for i in range(62000,62016):
 with np.load(C/f'circuit-{i}.npz') as d:ds.append(dict(d))
x,p,y,a=[np.stack([d[k] for d in ds]) for k in ['x','p','y','adj']]
for j,name in enumerate(['isolated','ring','sparse']):
 ds=[]
 for seed in [11,29,67]:
  guard();m=model('wide');m.load_state_dict(torch.load(f'phase10/cache/matched/{seed}-wide.pt',weights_only=False)[2])
  errors=[]
  for mode in [j,0] if j else [0]:
   v=rollout(m,x,p,a[:,mode]);b=y[:,j]
   rm,rel,f1,half=score(v.reshape(-1,128),b.reshape(-1,128),2)
   rows.append(dict(seed=seed,topology=name,feedback=bool(mode),rmse=rm,relative=rel,F1=f1,F05=half))
   errors.append(per(v,b).mean(2))
   np.testing.assert_allclose(errors[-1].mean(1),[rm,rel])
  if j:ds.append(errors[0]-errors[1])
 if j:ci.extend(pair(name,np.mean(ds,0)))
save(Path('phase11/circuits.csv'),rows);save(Path('phase11/circuit_pairs.csv'),ci)
