import sys
sys.path.insert(0,'phase13')
from bench import *
import train as tr,stats12 as st
from train import torch,nn,F
P=st.P=Path('phase14')
C=P/'cache'
class Causal(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv1d(216, 216, 3, dilation=2**i) for i in range(7)
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = x + F.gelu(layer(F.pad(x, (2 ** (i + 1), 0))))
        return x


class Fourier(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(100, 100, 16, dtype=torch.cfloat) / 10)
        self.mix = nn.Conv1d(100, 100, 1)

    def forward(self, x):
        z = torch.fft.rfft(x)[:, :, :16]
        r = torch.einsum("bim,iom->bom", z, self.w)
        return F.gelu(self.mix(x) + torch.fft.irfft(r, n=x.size(-1)))


class Control(nn.Module):
    def __init__(self, name):
        super().__init__()
        w = 216 if name == "tcn" else 100
        core = Causal() if w == 216 else nn.Sequential(*(Fourier() for _ in range(3)))
        self.net = nn.Sequential(
            nn.Conv1d(12 if w == 216 else 48, w, 1),
            core,
            nn.Conv1d(w, 32, 1),
            nn.GELU(),
            nn.Conv1d(32, 1, 1),
        )

    def forward(self, x):
        if self.net[0].in_channels == 48:
            parts = [x]
            for a, k in [(x[:, :1], 2), (x[:, 3:7], 4)]:
                for j in range(k):
                    phase = (np.pi * 2**j) * a * x[:, 7:8]
                    parts.extend([phase.sin(), phase.cos()])
            x = torch.cat(parts, 1)
        return self.net(x).squeeze(1)


class Shared(tr.Net):
    def __init__(self):
        super().__init__('w60')
        self.layer=nn.Embedding(2,4)
        self.cls=nn.Embedding(2,4)
    def forward(self,x):
        tag=x[:,8:,0].argmax(1)
        codes=self.layer(tag//2)+self.cls(tag%2)
        return super().forward(torch.cat([x[:,:8],codes[:,:,None].expand(-1,-1,128)],1))
def dataset(start,n,tags):
    xs=[];ys=[]
    for t in tags:
        r=[]
        for i in range(start,start+n):
            with np.load(C/f'{t}-{i}.npz') as d:r.append(dict(d))
        xs.append(features(np.vstack([v['x'] for v in r]),np.repeat([v['p'] for v in r],4,0),t))
        ys.append(np.vstack([v['y'] for v in r]))
    return torch.cat(xs),torch.FloatTensor(np.vstack(ys))
def fit(a,s,train,test,lr,budget,fold):
    t=C/f'{a}-{s}-{budget}-{lr}-{fold}'
    pred=Path(str(t)+'.npz')
    if pred.exists():return np.load(pred)['rmse'].item()
    torch.manual_seed(s)
    if a in ['tcn','fno']:m=Control(a)
    elif a=='shared':m=Shared()
    else:m=tr.Net('w404' if a=='gru' else 'w60')
    params=sum(v.numel()*(2 if v.is_complex() else 1) for v in m.parameters())
    if fold<0:assert 900000<params<1100000
    ck=Path(str(t)+'.pt')
    opt=torch.optim.Adam(m.parameters())
    j=0;secs=0
    if ck.exists():
        j,w,o,secs=torch.load(ck,weights_only=False)
        m.load_state_dict(w);opt.load_state_dict(o)
    start=time.perf_counter()
    x,y=train
    for k in range(j,budget):
        if k%25==0:tr.guard()
        idx=np.random.default_rng([s,k]).integers(len(x),size=16)
        opt.param_groups[0]['lr']=lr*(.05+.475*(1+np.cos(np.pi*k/(budget-1))))
        loss=F.mse_loss(m(x[idx]),(y[idx]+65)/30)
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if (k+1)%100==0:
            elapsed=secs+time.perf_counter()-start
            torch.save((k+1,m.state_dict(),opt.state_dict(),elapsed),str(t)+'.tmp')
            Path(str(t)+'.tmp').replace(ck)
    v=tr.predict(m.eval(),test[0]).numpy()*30-65
    b=test[1].numpy()
    rmse=np.sqrt(((v-b)**2).mean(1)).mean()
    with pred.with_suffix('.tmp').open('wb') as f:np.savez(f,v=v,y=b,rmse=rmse,params=params,seconds=secs+time.perf_counter()-start)
    pred.with_suffix('.tmp').replace(pred)
    print(t,rmse,flush=True)
    return rmse
seeds=[11,29,67]
names=['gru','tcn','fno']
if 'ARM' in os.environ:
    a=os.environ['ARM']
    if a in names:
        z=np.load('phase12/fit_inputs.npz')
        x,y,v,b=[torch.from_numpy(z[k]) for k in ['x','y','vx','b']]
        best=min([.001,.002],key=lambda lr:fit(a,11,(x,y),(v,b),lr,500,-1))
        test=dataset(927000,64,range(3))
        for s in seeds:fit(a,s,(x,y),test,best,3000,-1)
    else:
        fold=int(a)
        train=dataset(928000,128,[t for t in range(4) if t!=fold])
        test=dataset(929000,64,[fold])
        for s in seeds:
            for arm in ['onehot','shared']:fit(arm,s,train,test,.002,3000,fold)
else:
    rows=[];arms={};pairs=[('gru','tcn'),('gru','fno')]
    for f in sorted(C.glob('*-*-*-0.*-*.npz')):
        a,s,b,lr,fold=f.stem.split('-',4)
        z=np.load(f)
        name=a if fold=='-1' else a+fold
        ids=np.arange(len(z['y']))//4%64
        r=st.stats(z['v'],z['y'],ids)
        if int(b)==3000:arms.setdefault(name,[]).append(r)
        rows.append(dict(model=name,seed=s,steps=b,lr=lr,params=int(z['params']),seconds=float(z['seconds']),**dict(zip(st.keys,st.estimates([r])[0]))))
    pairs.extend((f'shared{k}',f'onehot{k}') for k in range(4))
    assert len(rows)==39 and all(len(z)==3 for z in arms.values())
    st.save('training.csv',rows)
    scores=st.summarize('models',arms,pairs)
    adj=[]
    for l,r in [pairs[0],pairs[-1]]:
        d=scores[l][:,0]-scores[r][:,0]
        lo,hi=np.quantile(d[1:],[1/120,119/120])
        adj.append(dict(left=l,right=r,delta=d[0],low=lo,high=hi))
    st.save('primary_models.csv',adj)
