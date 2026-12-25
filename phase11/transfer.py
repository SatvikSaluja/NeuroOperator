from train import *
from matched import model
def inputs(x,p,k):
 t=np.arange(64*k)/k;peak=np.log(10)/1.8
 ker=(np.exp(-t/5)-np.exp(-t/.5))/(np.exp(-peak/5)-np.exp(-peak/.5))
 g=np.array([[np.convolve(z,ker)[:len(t)] for z in row[1:]] for row in x])
 f=np.zeros((len(x),12,len(t)),np.float32)
 f[:,0]=x[:,0];f[:,1:3]=g*p[:,:2,None]*50;f[:,3:7]=(p[:,:,None]-1)*6
 f[:,7]=np.linspace(0,1,len(t));f[:,10]=1
 return torch.from_numpy(f)
def readgrid(r,k):
 rows=[]
 for i in range(61000,61016):
  with np.load(C/f'grid-{r}-{i}-{k}.npz') as d:rows.append(dict(d))
 return {a:np.concatenate([z[a] if a!='p' else np.repeat(z[a][None],5,0) for z in rows]) for a in rows[0]}
def interpolate(v,k,o):
 return np.stack([np.interp(np.arange(1,64*o+1)/o,np.arange(1,64*k+1)/k,z) for z in v])
@torch.no_grad()
def main():
 rows=[];costs=[]
 for seed in [11,29,67]:
  _,seconds,w,_,_=torch.load(f'phase10/cache/matched/{seed}-wide.pt',weights_only=False)
  m=model('wide');m.load_state_dict(w);m.eval()
  models=[('frozen',m)]
  for a in ['w60','exp']:
   f=C/f'{a}-{seed}-512-7200.pt'
   if f.exists():
    j,w,*_=torch.load(f,weights_only=False)
    if j==7200:
     net=Net(a);net.load_state_dict(w);models.append((a,net))
  for ratio in [1.,.8,.9,1.1,1.2]:
   for k in ([2,1,4,8,16] if ratio==1 else [2]):
    guard();d=readgrid(ratio,k);x=d['x'];p=d['p'];u=inputs(x,p,k)
    if k==2 and ratio==1:
     for n in [1,4,16,64,128,256]:
      ix=np.arange(n)%len(x);times=[]
      for _ in range(11):
       start=time.perf_counter();m(inputs(x[ix],p[ix],k));times.append(time.perf_counter()-start)
      per=np.median(times[1:])/n
      for dt in ['0.025','0.05']:
       solver=np.mean(d['cost'+dt])
       costs.append(dict(seed=seed,batch=n,dt=dt,neural_s=per,solver_s=solver,speedup=solver/per,training_s=seconds,fit_only_break_even=np.ceil(seconds/(solver-per)) if solver>per else 'never'))
    for name,net in models:
     if name=='frozen':v=net.head(net.state(net.embed(u).transpose(1,2))[0]).squeeze(-1)
     else:v=net(u,1/k)
     pred={name:v.numpy()*30-65}
     if name=='frozen' and ratio==1 and k==2:
      for dt in ['0.025','0.05']:pred[dt]=d[dt][:,7::8]
     for label,v in pred.items():
      for o in ([1,2,4,8,16] if ratio==1 else [2]):
       a=interpolate(v,k,o);b=d['y'][:,16//o-1::16//o]
       if label in ['0.025','0.05']:a=d[label][:,16//o-1::16//o]
       for j,family in enumerate(['step','ramp','noise','synaptic','chirp','all']):
        ix=slice(j,None,5) if j<5 else slice(None)
        rm,rel,f1,half=score(a[ix],b[ix],o)
        rows.append(dict(seed=seed,model=label,trunk=ratio,input_kHz=k,output_kHz=o,family=family,rmse=rm,relative=rel,F1=f1,F05=half))
 save(Path('phase11/transfer.csv'),rows);save(Path('phase11/cost.csv'),costs)
if __name__=='__main__':main()
