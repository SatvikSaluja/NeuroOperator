"""Fixed-budget GRU horizon extrapolation test. See preregistration."""
import sys,time,csv,datetime
from pathlib import Path
sys.path.insert(0,'phase8')
import shared
shared.P=Path('phase10')
shared.C=Path('phase10/cache')
from cell import load,forward
from shared import torch,np
from common import metrics
P=Path('phase10');C=P/'cache/horizon'
torch.set_num_threads(1)
def guard():
 if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime(2026,12,31,20,tzinfo=datetime.timezone.utc) or (P/'STOP').exists():raise SystemExit('cutoff')
 for bat in Path('/sys/class/power_supply').glob('BAT*/capacity'):
  if int(bat.read_text())<35 and (bat.parent/'status').read_text().strip()=='Discharging':raise SystemExit('battery reserve')
def features_long(x,p,train_len):
 n,_,l=x.shape
 t=np.arange(l)*.5;peak=np.log(10)/1.8
 k=(np.exp(-t/5)-np.exp(-t/.5))/(np.exp(-peak/5)-np.exp(-peak/.5))
 g=np.stack([[np.convolve(u,k)[:l] for u in row] for row in x[:,1:]])
 par=(p[:,:,None]-1)*6*np.ones((1,1,l))
 clock=np.broadcast_to((np.arange(l)/(train_len-1))[None,None,:],(n,1,l))
 f=np.concatenate([x[:,:1],g*p[:,:2,None]*50,par,clock],1)
 return torch.FloatTensor(f)
def read(split):
 records=[np.load(C/f'{split}-{i:04}.npz') for i in range(256 if split=='train' else 128)]
 x=np.stack([r['x'] for r in records]);p=np.stack([r['p'] for r in records]);y=np.stack([r['y'] for r in records])
 for r in records:r.close()
 return x,p,y
def path(h,s):return C/f'model-h{h}-s{s}.pt'
def train(h,s,train):
 f=path(h,s);start=0;hist=[];seconds=0.
 model=load('adapt',s,True);opt=torch.optim.Adam(model.parameters(),lr=.002)
 if f.exists():
  state=torch.load(f,weights_only=False);start=state['step'];hist=state['hist'];seconds=state['seconds'];model.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
 x,p,y=train;length={64:128,128:256,256:512}[h]
 xx=features_long(x.reshape(-1,3,1024)[:,:,:length],np.repeat(p,4,0),length)
 yy=torch.FloatTensor(((y[:,:,:length].reshape(-1,length)+65)/30))
 t0=time.perf_counter()
 for step in range(start,7200):
  guard();ix=np.random.default_rng([s,h,step]).integers(len(xx),size=8)
  opt.param_groups[0]['lr']=float(.0001+.00095*(1+np.cos(np.pi*step/7199)))
  pred=forward(model,'adapt',(xx[ix],None,None,None))[0]
  loss=torch.nn.functional.mse_loss(pred,yy[ix]);opt.zero_grad();loss.backward()
  torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step();hist.append(float(loss.detach()))
  if (step+1)%100==0:
   state=dict(step=step+1,hist=hist,seconds=seconds+time.perf_counter()-t0,model=model.state_dict(),opt=opt.state_dict())
   tmp=f.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(f)
 print('trained',h,s,flush=True)
def crossings(x):return np.flatnonzero((x>=0)&(np.r_[-65,x[:-1]]<0))
def f1(a,b,tol):
 hits=total=0
 for x,y in zip(a,b):
  p,q=crossings(x),crossings(y);total+=len(p)+len(q)
  i=j=0
  while i<len(p) and j<len(q):
   if p[i]+tol<q[j]:i+=1
   elif q[j]+tol<p[i]:j+=1
   else:hits+=1;i+=1;j+=1
 return 2*hits/total if total else np.nan
if __name__=='__main__':
 data={'train':read('train')}
 for h in [64,128,256]:
  for s in [11,29,67]:train(h,s,data['train'])
 pred=[]
 testx,tp,y=read('test')
 for h in [64,128,256]:
  length={64:128,128:256,256:512}[h]
  inp=features_long(testx.reshape(-1,3,1024),np.repeat(tp,4,0),length)
  ys=y.reshape(-1,1024)
  for s in [11,29,67]:
   guard();model=load('adapt',s,True).eval();ck=torch.load(path(h,s),weights_only=True);model.load_state_dict(ck['model'])
   with torch.no_grad():v=forward(model,'adapt',(inp,None,None,None))[0].numpy()*30-65
   np.savez_compressed(C/f'pred-h{h}-s{s}.npz',pred=v,y=ys)
   for duration in [256,512]:
    for start in range(0,duration,32):
     lo,hi=start*2,(start+32)*2;a,b=v[:,lo:hi],ys[:,lo:hi];e=a-b
     for fam in ['all','step','ramp','noise','synaptic']:
      idx=np.arange(len(a)) if fam=='all' else np.arange(['step','ramp','noise','synaptic'].index(fam),len(a),4)
      rm=np.sqrt((e[idx]**2).mean(1));rel=e[idx].std(1)/b[idx].std(1)
      # Bootstrap independent parameter profiles, averaging four drives and seeds.
      pred.append(dict(horizon_ms=h,test_ms=duration,window_ms=start,family=fam,seed=s,
       rmse=float(rm.mean()),relative=float(rel.mean())))
     if start==0:
      e=v[:,:2*duration]-ys[:,:2*duration];b=ys[:,:2*duration]
      pred.append(dict(horizon_ms=h,test_ms=duration,window_ms='full',family='all',seed=s,
      rmse=float(np.sqrt((e**2).mean(1)).mean()),relative=float((e.std(1)/b.std(1)).mean()),
      F1_1ms=f1(v[:,:duration*2],ys[:,:duration*2],2),F1_0_5ms=f1(v[:,:duration*2],ys[:,:duration*2],1)))
 with open(P/'horizon_scores.csv','w') as f:
  w=csv.DictWriter(f,list(pred[0])+["F1_1ms","F1_0_5ms"],lineterminator='\n');w.writeheader();w.writerows(pred)
