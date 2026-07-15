import copy,json,time,resource
from pathlib import Path
from models import *

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
O=Path('out')
names=['mlp','cnn','deep','fno','film','small','low','half','blind']
seeds=[11,29,67]

def load(training=False):
    groups={}
    for label,i,*params in json.loads(Path('data/manifest.json').read_text()):
        if training and label not in ("train","val"): continue
        with np.load(f'data/{label}_{i}.npz') as f:
            assert np.array_equal(params,f['params'])
            groups.setdefault(label,[]).append((params,f['y'][:,:320:2],float(f['seconds']),int(f['rss'])))
    return {k:tuple(map(np.array,zip(*v))) for k,v in groups.items()}

def inputs(name,p,n=80):
    x=features(p,n)
    if name.endswith('blind'):
        x[:,3:]=0
    return x

def fit(name,seed,data):
    path=O/f'{name}{seed}.pt'
    if path.exists():
        return
    torch.manual_seed(seed)
    start=time.perf_counter()
    size=128 if name=='half' else 256
    p,y=data['train'][:2]
    scale=np.sqrt(np.mean(y[:size,:,::2]**2,axis=(0,2),keepdims=True))
    def pair(k,n):
        p,y=data[k][:2]
        return inputs(name,p[:n]),torch.tensor(y[:n,:,::2]/scale,dtype=torch.float32)
    x,y=pair('train',size)
    vx,vy=pair('val',40)
    model=Model(name)
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    best=np.inf
    history=[]
    for epoch in range(45):
        losses=[]
        for idx in torch.randperm(size).split(32):
            opt.zero_grad()
            loss=F.mse_loss(model(x[idx]),y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        with torch.no_grad():
            score=F.mse_loss(model(vx),vy).item()
        history.append((float(np.mean(losses)),score))
        if score<best:
            best=score
            state=copy.deepcopy(model.state_dict())
            at=epoch
    info=dict(name=name,seed=seed,train_s=time.perf_counter()-start,val=best,
              epoch=at,parameters=sum(z.numel() for z in model.parameters()),
              rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(info),flush=True)
    torch.save(dict(state=state,scale=torch.tensor(scale),history=history,info=info),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)

def restore(name,seed):
    ck=torch.load(O/f'{name}{seed}.pt',weights_only=True)
    model=Model(name)
    model.load_state_dict(ck['state'])
    return model.eval(),ck['scale'],ck['info']

if __name__=='__main__':
    import sys
    data=load(True)
    for seed in seeds:
        for name in names:
            if not sys.argv[1:] or name in sys.argv[1:]:
                fit(name,seed,data)
