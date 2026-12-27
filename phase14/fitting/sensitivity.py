from net import *
from report import metrics,save
import json
D=C/'diff'
h=json.load(open(P/'convergence.json'))['step']
def data(kind):
 rows=[]
 for i in range(256 if kind=='train' else 64):
    with np.load(D/f'{kind}{i}.npz') as z:rows.append(dict(z))
 return [torch.FloatTensor(np.stack([r[k] for r in rows])) for k in ['x','p','v','z']]
def times(v):
 ind=torch.where((v[:-1]<0)&(v[1:]>=0))[0]
 return (ind-v[ind]/(v[ind+1]-v[ind]).clamp_min(1e-5))/128
def timing(u,v):
 good=[];skipped=0
 for a,b in zip(u,v):
    s,t,x,y=[times(z) for z in (*a,*b)]
    if len(s)==len(t)==len(x)==len(y):
        if len(s):good.append((s-t-x+y).square())
    else:skipped+=1
 return (torch.cat(good).mean()/(4*h*h) if good else 0),skipped
def perturb(m,p,x,d):
 a=torch.stack([p-h*d,p+h*d],1).flatten(0,1)
 return m(a,x.repeat_interleave(2,0)).reshape(-1,2,128)*30-65
def fit(arm):
 torch.manual_seed(11);m=Net();opt=torch.optim.Adam(m.parameters())
 ck=D/(arm+'.pt');start=bad=0
 if ck.exists():
    start,w,o,bad=torch.load(ck,weights_only=False);m.load_state_dict(w);opt.load_state_dict(o)
 if start==30000:return
 records=[]
 for j in range(1024):
    with np.load(C/f'train{j}.npz') as z:records.append(dict(z))
 x,y=[torch.FloatTensor(np.vstack([z[k] for z in records])) for k in ['x','y']]
 p=torch.FloatTensor(np.repeat([z['p'] for z in records],4,0))
 X,A,_,Z=data('train')
 for j in range(start,30000):
    if j%100==0:guard()
    i=np.random.default_rng([11,j]).integers(len(x),size=16)
    opt.param_groups[0]['lr']=.0001+.00095*(1+np.cos(np.pi*j/29999))
    loss=(m(p[i],x[i])-(y[i]+65)/30).square().mean()
    rng=np.random.default_rng([144,j]);u=rng.integers(256,size=4);k=rng.integers(10,size=4)
    pred=perturb(m,A[u],X[u],torch.eye(30)[k]);true=Z[u,k]
    loss=loss+.01*((pred-true).diff(dim=1)/(60*h)).square().mean()
    if arm=='spike':
        t,n=timing(pred,true);bad+=n;loss=loss+.001*t
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
    if (j+1)%250==0:
        torch.save((j+1,m.state_dict(),opt.state_dict(),bad),ck.with_suffix('.tmp'));ck.with_suffix('.tmp').replace(ck)
        print(arm,j+1,float(loss.detach()),bad,flush=True)
@torch.no_grad()
def evaluate():
 rows=[];out=[];pairs=[]
 for kind in ['valid','basket']:
    x,p,v,z=data(kind)
    for arm in ['base','jac','spike']:
        m=Net();q=torch.load((C if arm=='base' else D)/(arm+'.pt'),weights_only=False)
        assert q[0]==30000
        m.load_state_dict(q[1]);m.eval()
        u=m(p,x)*30-65
        b=torch.stack([perturb(m,p,x,d) for d in torch.eye(30)[:10]],1)
        J,L=[a.diff(dim=2).squeeze(2).double()/(2*h) for a in (b,z)]
        cos=nn.functional.cosine_similarity(J,L,dim=2)
        cos[(J.norm(dim=2)==0)|(L.norm(dim=2)==0)]=torch.nan
        e=(J-L).flatten(1).norm(dim=1)/L.flatten(1).norm(dim=1).clamp_min(1e-10)
        eig=[torch.linalg.eigvalsh(a@a.transpose(1,2)) for a in [J,L]]
        for i in range(len(x)):
            rm,rel,hit,den,half,_=metrics(u[i:i+1].numpy(),v[i:i+1].numpy())
            t,n=timing(b[i],z[i])
            r=dict(kind=kind,arm=arm,cell=i,rmse=rm,relative=rel,hits=hit,den=den,half=half,jac=float(e[i]),unmatched=n,time_mse=float(t),spectrum=float((eig[0][i]-eig[1][i]).norm()/eig[1][i].norm().clamp_min(1e-10)))
            for j in range(10):
                r[f'cos{j}']=float(cos[i,j]);r[f'pred{j}']=float(eig[0][i,j]);r[f'true{j}']=float(eig[1][i,j])
            rows.append(r)
        sub=rows[-64:]
        den=sum(r['den'] for r in sub)
        out.append(dict(kind=kind,arm=arm,F1=sum(r['hits'] for r in sub)/den,F05=sum(r['half'] for r in sub)/den,**{k:np.mean([r[k] for r in sub]) for k in ['rmse','relative','jac','unmatched','spectrum']}))
        a=np.array([[r['jac'],r['rmse']] for r in sub])
        if arm=='base':base=a;continue
        ix=np.random.default_rng(144).integers(64,size=(5000,64))
        lo,hi=np.quantile(a[ix].mean(1)/base[ix].mean(1),[.025,.975],axis=0)
        pairs.append(dict(kind=kind,arm=arm,jac_low=lo[0],jac_high=hi[0],rmse_low=lo[1],rmse_high=hi[1],gate=bool(hi[0]<=.7 and hi[1]<=1.05) if kind=='valid' else 'diagnostic'))
 save('sensitivity_cells.csv',rows);save('sensitivity.csv',out);save('gate.csv',pairs)
if 'ARM' in os.environ:fit(os.environ['ARM'])
else:evaluate()
