import sys,os,time
sys.path.insert(0,'phase10')
from matched import torch,nn,np,Path,F,data,guard,size,score,save
from horizon_fit import read,features_long
C=Path('phase11/cache')
class Net(nn.Module):
 def __init__(self,arm):
  super().__init__()
  w=int(arm[1:]) if arm.startswith('w') else 24 if arm=='distill' else 60
  self.arm=arm
  self.embed=nn.Conv1d(12,w,1)
  self.state=nn.GRU(w,w,batch_first=True)
  self.head=nn.Sequential(nn.Linear(w,32),nn.GELU(),nn.Linear(32,1))
 def forward(self,x,dt=.5):
  u=self.embed(x).transpose(1,2)
  if self.arm in ['exp','linear','raw']:
   g=self.state
   a=F.linear(u,g.weight_ih_l0,g.bias_ih_l0)
   h=a.new_zeros(len(x),g.hidden_size);seq=[]
   for v in a.unbind(1):
    r,z,q=v.chunk(3,-1)
    rr,zz,qq=F.linear(h,g.weight_hh_l0,g.bias_hh_l0).chunk(3,-1)
    rate=F.softplus(-z-zz)
    alpha=(dt*rate).clamp(max=1) if self.arm=='linear' else -torch.expm1(-dt*rate)
    h=h+alpha*(torch.tanh(q+torch.sigmoid(r+rr)*qq)-h);seq.append(h)
   u=torch.stack(seq,1)
  else:u=self.state(u)[0]
  out=self.head(u).squeeze(-1)
  if self.arm=='residual':
   t=torch.arange(x.shape[-1],device=x.device)*dt
   k=torch.exp(-t/10)*(1-np.exp(-dt/10))
   out=out+F.conv1d(F.pad(x[:,:1],(len(t)-1,0)),k.flip(0)[None,None])[:,0]
  return out
def horizon():
 x,p,y=read('train');f=features_long(x.reshape(-1,3,1024),np.repeat(p,4,0),512)
 f=torch.cat([f,torch.zeros(len(f),4,1024)],1);f[:,10]=1
 return f,torch.FloatTensor(y.reshape(-1,1024))
def samples(n,raw=False):
 x,y,_=data(51000,n,3)
 if raw:
  for t in range(3):
   for j in range(n):
    with np.load(f'phase10/cache/grid/{t}-{51000+j}.npz') as d:
     ix=4*(t*n+j)
     x[ix:ix+4,1:3]=torch.tensor(d['x'][:,1:]*d['p'][None,:2,None]*50)
 return x,y[:,7::8]
def predict(m,x):
 with torch.no_grad():return torch.cat([m(v) for v in x.split(32)])
def fit(s,arm,n,end,budget,train,val):
 key=f'{arm}-{s}-{n}-{budget}'
 ck=C/(key+'.pt');guard()
 torch.manual_seed(s);m=Net(arm);opt=torch.optim.Adam(m.parameters())
 start=0;elapsed=0;rows=[]
 if ck.exists():
  start,w,o,elapsed,rows=torch.load(ck,weights_only=False)
  m.load_state_dict(w);opt.load_state_dict(o)
 if start>=end:return
 x,y=train;vx,vy=val
 horizon_arm=arm.startswith('h')
 if horizon_arm:
  x=x.clone();vx=vx.clone()
  if 'clock' not in arm:x[:,7]=0;vx[:,7]=0
  elif n==512:x[:,7]*=511/1023;vx[:,7]*=511/1023
 if arm=='distill':
  ys=[]
  for seed in [11,29,67]:
   a=Net('w60');state=torch.load(C/f'w60-{seed}-512-7200.pt',weights_only=False)
   assert state[0]==7200
   a.load_state_dict(state[1]);ys.append(predict(a,x))
  y=(y+torch.stack(ys).mean(0)*30-65)/2
 begin=time.monotonic()
 for j in range(start,end):
  if j%10==0:guard()
  rng=np.random.default_rng([s,j]);ix=rng.integers(len(x),size=16)
  l=2*n if horizon_arm else 128
  if arm=='hrandom':l=int(rng.integers(1,l//128+1))*128
  opt.param_groups[0]['lr']=float(.0001+.00095*(1+np.cos(np.pi*j/(budget-1))))
  a=m(x[ix,:,:l]);b=(y[ix,:l]+65)/30
  loss=F.mse_loss(a,b)
  if arm=='deriv':loss=loss+.2*F.mse_loss(a.diff(),b.diff())
  if arm=='spike':loss=loss+.05*F.binary_cross_entropy_with_logits((a*30-65)/4,(b>=65/30).float())
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
  if (j+1)%100==0:
   seconds=elapsed+time.monotonic()-begin
   if j+1==end:
    v=predict(m,vx).numpy()*30-65;b=vy.numpy()
    for k in ([-1]+list(range(16)) if horizon_arm else [-1]):
     sl=slice(None) if k<0 else slice(k*64,k*64+64)
     rm,rel,f1,half=score(v[:,sl],b[:,sl],2)
     rows.append(dict(arm=arm,seed=s,n=n,budget=budget,step=end,window=k,params=size(m),seconds=seconds,rmse=rm,relative=rel,F1=f1,F05=half))
     if k==-1:print(key,end,rm,rel,f1,flush=True)
    np.savez_compressed(C/f'{key}-{end}.npz',v=v,b=b)
    save(C/f'{key}.csv',rows)
   torch.save((j+1,m.state_dict(),opt.state_dict(),seconds,rows),ck.with_suffix('.tmp'));ck.with_suffix('.tmp').replace(ck)
def run():
 s=int(os.getenv('SEED','11'))
 if os.getenv('LONG'):
  x,y=horizon()
  for end in (300,1800):
   for n in (256,512):
    for a in ['hclock','hzero','hrandom']:fit(s,a,n,end,1800,(x[:768],y[:768]),(x[768:],y[768:]))
  return
 v,b,_=data(42000,64,3);val=(v,b[:,7::8])
 base=samples(512)
 for end in (300,1800,7200):
  for arm in ['w60','exp','w96','deriv','spike','residual','linear','w128','w192','raw']:
   if arm=='raw':
    vx=v.clone()
    for t in range(3):
     for j in range(64):
      with np.load(f'phase10/cache/grid/{t}-{42000+j}.npz') as d:
       i=4*(64*t+j);vx[i:i+4,1:3]=torch.tensor(d['x'][:,1:]*d['p'][None,:2,None]*50)
    fit(s,arm,512,end,7200,samples(512,True),(vx,val[1]))
   else:fit(s,arm,512,end,7200,base,val)
  for n in [1024,2048,4096]:
   if all(Path(f'phase10/cache/grid/{t}-{51000+n-1}.npz').exists() for t in range(3)):
    fit(s,'w60',n,end,7200,samples(n),val)
 for budget in [15000,30000]:fit(s,'w60',512,budget,budget,base,val)
if __name__=='__main__':run()
