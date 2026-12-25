"""Matched-capacity controls. One worker per seed, then a single final scorer."""
from grid_fit import Model,data,score,guard,torch,nn,np,F,Path,csv,os,time
C=Path('phase10/cache/matched')
C.mkdir(exist_ok=True)
arms=['gru','wide','multi']
seeds=[11,29,67]
def model(a):
 m=Model('gru' if a=='wide' else a)
 if a=='wide':
  m.embed=nn.Conv1d(12,60,1)
  m.state=nn.GRU(60,60,batch_first=True)
  m.head[0]=nn.Linear(60,32)
 return m
def size(m):return sum(p.numel() for p in m.parameters())
def save(file,rows):
 tmp=file.with_suffix('.part')
 with tmp.open('w') as f:
  w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 tmp.replace(file)
def predict(m,x):
 with torch.no_grad():return torch.cat([m(u) for u in x.split(64)]).numpy()*30-65
def report(a,s,j,v,b,t,m,seconds):
 for typ in [-1,0,1,2]:
  ix=t>=0 if typ==-1 else t==typ
  rm,rel,f1,half=score(v[ix],b[ix],2)
  yield dict(arm=a,seed=s,step=j,type=typ,parameters=size(m),train_s=seconds,rmse=rm,relative=rel,F1=f1,F05=half)
def fit(s):
 guard()
 x,y,_=data(41000,512,3)
 vx,vy,vt=data(42000,64,3)
 for end in [300,1800,7200]:
  for a in arms:
   guard()
   torch.manual_seed(s);m=model(a);opt=torch.optim.Adam(m.parameters())
   f=C/f'{s}-{a}.pt';start=0;elapsed=0.;rows=[]
   if f.exists():
    start,elapsed,weights,state,rows=torch.load(f,weights_only=False)
    m.load_state_dict(weights);opt.load_state_dict(state)
   if start>=end:continue
   clock=time.monotonic()
   for j in range(start,end):
    if j%25==0:guard()
    ix=np.random.default_rng([s,j]).integers(len(x),size=16)
    opt.param_groups[0]['lr']=float(.0001+.00095*(1+np.cos(np.pi*j/7199)))
    loss=F.mse_loss(m(x[ix]),(y[ix,7::8]+65)/30)
    opt.zero_grad();loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
    if (j+1)%100==0:
     seconds=elapsed+time.monotonic()-clock
     if j+1==end:
      rows.extend(report(a,s,end,predict(m,vx),vy[:,7::8].numpy(),vt.numpy(),m,seconds))
      save(C/f'{s}-{a}.csv',rows)
      print(s,a,end,rows[-4],flush=True)
     torch.save((j+1,seconds,m.state_dict(),opt.state_dict(),rows),f.with_suffix('.tmp'))
     f.with_suffix('.tmp').replace(f)
def final():
 guard()
 models={}
 for s in seeds:
  for a in arms:
   j,elapsed,w,_,_=torch.load(C/f'{s}-{a}.pt',weights_only=False)
   assert j==7200
   m=model(a);m.load_state_dict(w);models[s,a]=m,elapsed
 x,y,t=data(43000,128,3);b=y[:,7::8].numpy()
 rows=[];metrics={a:[] for a in arms}
 for (s,a),(m,elapsed) in models.items():
  v=predict(m,x)
  np.savez_compressed(C/f'pred-{s}-{a}.npz',v=v,b=b)
  rows.extend(report(a,s,7200,v,b,t.numpy(),m,elapsed))
  e=v-b
  metrics[a].append(np.stack([np.sqrt((e**2).mean(1)),e.std(1)/b.std(1)]).reshape(2,3,128,4).mean((1,3)))
 save(Path('phase10/matched_test.csv'),rows)
 out=[]
 ix=np.random.default_rng(51).integers(128,size=(5000,128))
 for control in ['wide','gru']:
  d=np.mean(metrics['multi'],0)-np.mean(metrics[control],0)
  for name,v in zip(['rmse','relative'],d):
   low,high=np.quantile(v[ix].mean(1),[.025,.975])
   out.append(dict(control=control,metric=name,difference=v.mean(),low=low,high=high))
 save(Path('phase10/matched_pairs.csv'),out)
if __name__=='__main__':
 assert abs(size(model('wide'))/size(model('multi'))-1)<.1
 if os.getenv('SEED'):fit(int(os.environ['SEED']))
 else:final()
