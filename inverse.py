"""Finite prior posterior and direct HNN candidate replay."""
from evaluate import *
from scipy.special import softmax,entr
from scipy.spatial.distance import cdist

def observe(y,mode):
    # protocol x case x layer x time
    if mode=='layers':
        return y[0,:,:,20:76:4].reshape(len(y[0]),-1)
    z=y.sum(2)
    if mode=='early':
        return z[0,:,20:48:4]
    if mode=='dense':
        return z[0,:,20:76:2]
    if mode=='both':
        return np.hstack(z[:,:,20:76:4])
    return z[int(mode=='second'),:,20:76:4]

def posterior(obs,bank,sigma):
    return softmax(-.5*cdist(obs,bank,'sqeuclidean')/sigma**2,axis=1)

def main():
    data=load()
    theta=data['grid0'][0][:,:2]
    real=np.stack([data['grid'+str(i)][1][:,:,::2] for i in range(2)])
    raw=np.load(O/'pred.npz')
    banks={'hnn':real}
    with torch.no_grad():
        for name in ['fixedfno','fixedmlp']:
            ensemble=[restore(name,s)[:2] for s in seeds]
            banks[name]=np.stack([np.mean([(m(features(data['grid'+str(i)][0]))*scale).numpy() for m,scale in ensemble],0) for i in range(2)])
    for name in dict.fromkeys(["fno","half","ridge",(O/"winner").read_text()]):
        banks[name]=np.stack([raw[name+'_grid'+str(i)].mean(0) for i in range(2)])
    off=np.stack([[np.load(f'data/off{j}_{i}.npz')['y'][:,:320:4] for i in range(32)] for j in range(2)])
    params=np.array([np.load(f'data/off0_{i}.npz')['params'][:2] for i in range(32)])
    rows=[]
    details={}
    for split,y,truth in [('grid',real,theta),('off',off,params)]:
        for mode in ['early','single','second','layers','both','dense']:
            clean=observe(y,mode)
            rng=np.random.default_rng(919)
            noise=rng.normal(size=(16*len(clean),clean.shape[1]))
            t=np.tile(truth,(16,1))
            for sigma in [.001,.003]:
                obs=np.tile(clean,(16,1))+sigma*noise
                for name in ['prior','random8',*banks]:
                    start=time.perf_counter()
                    bank=observe(banks.get(name,real),mode)
                    if name=='prior':
                        p=np.ones((len(t),64))/64
                    elif name=='random8':
                        idx=np.argsort(np.random.default_rng(777).random((len(t),64)),1)[:,:8]
                        p=np.zeros((len(t),64))
                        np.put_along_axis(p,idx,softmax(-.5*np.sum((obs[:,None]-bank[idx])**2,2)/sigma**2,axis=1),axis=1)
                    else:
                        p=posterior(obs,bank,sigma)
                    elapsed=time.perf_counter()-start
                    point=p@theta
                    pick=p.argmax(1)
                    err=abs(point-t)
                    loss=err.mean(1).reshape(16,-1).mean(0)
                    lo,hi=ci(loss)
                    order=np.argsort(-p,axis=1)
                    cdf=np.take_along_axis(p,order,1).cumsum(1)
                    keep=(cdf-np.take_along_axis(p,order,1))<.9
                    cover=np.mean((keep & (order==np.arange(len(t))[:,None]%64)).any(1)) if split=='grid' else None
                    replay=real[0,pick].sum(1)
                    clean0=np.tile(y[0].sum(1),(16,1))
                    re=norm(replay-clean0)/norm(clean0)
                    pe=abs(theta[pick]-t).mean(1)
                    if name in ('hnn','prior') and sigma==.001:
                        details[f'{split}_{mode}_{name}']=loss
                    if mode=='single' and sigma==.001:
                        details[split+name+'posterior']=p
                        details[split+name+'map']=np.c_[t,theta[pick],re,pe]
                    rows.append(dict(split=split,mode=mode,sigma=sigma,method=name,
                         mae=loss.mean(),lo=lo,hi=hi,a=err[:,0].mean(),b=err[:,1].mean(),
                         map_mae=pe.mean(),replay=re.mean(),ambiguous=np.mean((re<.25)&(pe>.15)),
                         hpd90=cover,entropy=entr(p).sum(1).mean(),us=elapsed*1e6/len(t)))
    table('inverse.csv',rows)
    np.savez_compressed(O/'posterior.npz',**details)
    # Search clean full waveforms among separated grid points.
    z=real[0].sum(1)
    dist=cdist(z,z)/((norm(z)[:,None]+norm(z))/2)
    dist[cdist(theta,theta,'cityblock')<=.3+1e-9]=np.inf
    i,j=np.unravel_index(np.argmin(dist),dist.shape)
    print(i,j,theta[i],theta[j],dist[i,j])
    print('second',norm(real[1,i].sum(0)-real[1,j].sum(0))/np.mean(norm(real[1,[i,j]].sum(1))))

if __name__=='__main__':
    main()
