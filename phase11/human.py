import csv,sys,json,hashlib
from train import *
from cell import load,forward
P=Path('phase10')
draws=json.load(open(P/'eligible_draws.json'))
train={};val={}
for r in csv.DictReader(open(P/'trainval.csv')):
 if not int(r['used']):continue
 assert r['split'] in ('train','validation')
 a=r['asset_id']
 with np.load(P/f'cache/human-{a}.npz') as d:
  x,y,amp,count,sw=[d[k] for k in ['x','y','amp','count','sweep']]
 if r['split']=='validation':val[r['donor']]=(x,y);continue
 keep=np.arange(len(sw))!=max(range(len(sw)),key=lambda i:hashlib.sha256(f'{a}:{sw[i]}'.encode()).hexdigest())
 good=keep&(amp>0)&(count>0)
 train[r['donor']]=(x[keep],y[keep],amp[good].min()/1000 if good.any() else np.nan)
def stack(rows,scale):
 x,y=[np.concatenate([row[i] for row in rows]) for i in (0,1)]
 z=np.zeros((len(x),3,128));z[:,0]=x*scale
 offset=y[:,:16].mean(1,keepdims=True)+65
 return features_long(z,np.ones((len(x),4)),128),torch.FloatTensor((y-offset+65)/30),y,offset
def run(n,d,s,arm):
 guard()
 key=f'human-{arm}-{n}-{d}-{s}';out=C/(key+'.csv')
 if out.exists():return
 donors=[train[i] for i in draws[str(n)][d]]
 scales=[v[2] for v in donors if np.isfinite(v[2])]
 if arm=='proxy' and not scales:
  print(key,'no training spikes',flush=True);(C/(key+'.skip')).write_text('no positive spiking step');return
 scale=.5/np.median(scales) if arm=='proxy' else 1
 x,t,_,_=stack(donors,scale);vx,_,y,off=stack(list(val.values()),scale)
 m=load('adapt',s,True);opt=torch.optim.Adam(m.parameters());start=0
 ck=C/(key+'.pt')
 if ck.exists():
  start,w,o=torch.load(ck,weights_only=False);m.load_state_dict(w);opt.load_state_dict(o)
 for j in range(start,300):
  if j%25==0:guard()
  ix=np.random.default_rng([s,d,n,j]).integers(len(x),size=16)
  opt.param_groups[0]['lr']=float(.0001+.00095*(1+np.cos(np.pi*j/299)))
  pred=forward(m,'adapt',(x[ix],None,None,None))[0]
  loss=F.mse_loss(pred,t[ix]);opt.zero_grad();loss.backward()
  nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
  if (j+1)%100==0:
   torch.save((j+1,m.state_dict(),opt.state_dict()),ck.with_suffix('.tmp'));ck.with_suffix('.tmp').replace(ck)
 with torch.no_grad():v=forward(m,'adapt',(vx,None,None,None))[0].numpy()*30-65+off
 rm,rel,f1,half=score(v,y,2)
 np.savez_compressed(C/(key+'.npz'),v=v)
 save(out,[dict(arm=arm,n=n,draw=d,seed=s,scale=scale,rmse=rm,relative=rel,F1=f1,F05=half)])
 print(key,rm,rel,f1,flush=True)
if __name__=='__main__':
 for d in range(5):
  for n in (16,1,4):
   for s in (11,29,67):
    for arm in ('rest','proxy'):run(n,d,s,arm)
