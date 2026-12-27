from physical import *
import torch,time
from torch import nn
torch.set_num_threads(1)
class Net(nn.Module):
 def __init__(self):
    super().__init__()
    self.embed=nn.Linear(32,60)
    self.state=nn.GRU(60,60,batch_first=True)
    self.head=nn.Sequential(nn.Linear(60,32),nn.GELU(),nn.Linear(32,1))
 def forward(self,p,x):
    t=torch.arange(x.shape[1],dtype=x.dtype).expand_as(x)/127
    a=torch.cat([x[:,:,None],t[:,:,None],(p[:,None]-.5).expand(-1,x.shape[1],-1)*2],2)
    return self.head(self.state(self.embed(a))[0]).squeeze(-1)
def fit(seed=11):
 torch.manual_seed(seed);m=Net();opt=torch.optim.Adam(m.parameters())
 ck=C/('base.pt' if seed==11 else f'aux{seed}.pt');start=0
 if ck.exists():
    start,w,o=torch.load(ck,weights_only=False);m.load_state_dict(w);opt.load_state_dict(o)
 if start==30000:return
 records=[]
 for j in range(1024):
    with np.load(C/f'train{j}.npz') as z:records.append(dict(z))
 x,y=[torch.FloatTensor(np.vstack([z[k] for z in records])) for k in ['x','y']]
 p=torch.FloatTensor(np.repeat([z['p'] for z in records],4,0))
 for j in range(start,30000):
    if j%100==0:guard()
    i=np.random.default_rng([seed,j]).integers(len(x),size=16)
    opt.param_groups[0]['lr']=.0001+.00095*(1+np.cos(np.pi*j/29999))
    loss=(m(p[i],x[i])-(y[i]+65)/30).square().mean()
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
    if (j+1)%250==0:
        torch.save((j+1,m.state_dict(),opt.state_dict()),ck.with_suffix('.tmp'));ck.with_suffix('.tmp').replace(ck)
        print(j+1,float(loss.detach()),flush=True)
if __name__=='__main__':fit(int(os.getenv('SEED','11')))
