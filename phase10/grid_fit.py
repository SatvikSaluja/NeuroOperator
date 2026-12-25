from horizon_fit import features_long,guard,torch,np,Path,csv
from torch import nn
from torch.nn import functional as F
import os,time
torch.set_num_threads(1)
C=Path('phase10/cache/grid')
def data(base,n,types=4):
 rows=[]
 for t in range(types):
  for j in range(base,base+n):
   with np.load(C/f'{t}-{j}.npz') as d:
    rows.append((d['x'],d['p'],d['y']))
 x,p,y=map(np.stack,zip(*rows))
 x=features_long(x.reshape(-1,3,128),np.repeat(p,4,0),128)
 tag=torch.arange(types).repeat_interleave(4*n)
 return torch.cat([x,F.one_hot(tag,4).float()[:,:,None].expand(-1,-1,128)],1),torch.tensor(y.reshape(-1,1024),dtype=torch.float32),tag
class Model(nn.Module):
 def __init__(self,arm):
  super().__init__()
  self.arm=arm
  self.embed=nn.Conv1d(12,24,1)
  if arm in ('spectral','multi'):self.w=nn.Parameter(torch.randn(24,24,12,2)*.05)
  if arm in ('local','multi'):self.local=nn.Sequential(nn.Conv1d(24,24,5,padding=2),nn.GELU(),nn.Conv1d(24,24,5,padding=4,dilation=2))
  if arm in ('gru','multi'):self.state=nn.GRU(24,24,batch_first=True)
  self.head=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Linear(32,1))
 def forward(self,x,k=2,interp=False):
  z=self.embed(x);u=z
  if hasattr(self,'w'):
   a=torch.fft.rfft(z)
   u=u+torch.fft.irfft(torch.einsum('bim,iom->bom',a[:,:,:12],torch.view_as_complex(self.w)),n=128)
  if hasattr(self,'local'):u=u+self.local(z)
  u=u.transpose(1,2)
  if hasattr(self,'state'):u=self.state(u)[0]
  if interp:u=self.head(u)
  t=torch.arange(1,64*k+1)*2/k-1
  i=t.floor().long().clamp(0,127)
  v=torch.lerp(u[:,i],u[:,(i+1).clamp(max=127)],(t-i).clamp(0,1)[None,:,None])
  return (v if interp else self.head(v)).squeeze(-1)
def score(v,y,k):
 e=v-y
 rm=np.sqrt((e**2).mean(1));rel=e.std(1)/y.std(1)
 from horizon_fit import f1
 return [rm.mean(),rel.mean(),f1(v,y,k),f1(v,y,k//2)]
def run(arm,s,hold):
 guard()
 key=f'{arm}-{s}-{hold}'
 out=C/(key+'.csv')
 if out.exists():return
 torch.manual_seed(s)
 m=Model(arm);opt=torch.optim.Adam(m.parameters(),.002)
 idx=np.flatnonzero((tag.numpy()%2==0) if hold==4 else tag.numpy()!=hold)
 ck=C/(key+'.pt');start=0;elapsed=0
 if ck.exists():
  start,elapsed,w,o=torch.load(ck,weights_only=True);m.load_state_dict(w);opt.load_state_dict(o)
 begin=time.monotonic()
 for j in range(start,300):
  if j%25==0:guard()
  ix=np.random.default_rng([s,j]).choice(idx,16)
  opt.param_groups[0]['lr']=float(.0001+.00095*(1+np.cos(np.pi*j/299)))
  loss=F.mse_loss(m(x[ix]),(y[ix,7::8]+65)/30)
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
  if (j+1)%100==0:
   torch.save((j+1,elapsed+time.monotonic()-begin,m.state_dict(),opt.state_dict()),ck.with_suffix('.tmp'));ck.with_suffix('.tmp').replace(ck)
 rows=[]
 with torch.no_grad():
  for t in range(4):
   if (hold==4 and t%2==0) or (0<=hold<4 and t!=hold):continue
   for k in [1,2,4,8,16]:
    truth=vy[vt==t,16//k-1::16//k].numpy()
    for mode in ['latent','linear','rest']:
     pred=m(vx[vt==t],k,mode=='linear').numpy()*30-65 if mode!='rest' else np.full_like(truth,-65)
     rows.append([arm,s,hold,t,k,mode,sum(p.numel() for p in m.parameters()),elapsed+time.monotonic()-begin,*score(pred,truth,k)])
     if mode=='latent' and k==2:print(key,t,rows[-1][-4:],flush=True)
 with out.with_suffix('.part').open('w') as f:
  w=csv.writer(f);w.writerow('arm seed held type kHz decoder params cumulative_seconds rmse relative f1_1ms f1_halfms'.split());w.writerows(rows)
 out.with_suffix('.part').replace(out)
if __name__=='__main__':
 x,y,tag=data(32000,64);vx,vy,vt=data(33000,24)
 for s in [11,29,67]:
  for h in [-1,4,0,1,2,3]:
   for arm in ['gru','multi','local','spectral']:run(arm,s,h)
