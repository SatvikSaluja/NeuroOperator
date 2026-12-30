"""HNN restricted parameter fits with true nonlinear traces."""
from library import *
from metrics import write,metrics
import csv
R=Path('phase15/cache')
seeds=[0,11,29,67,83,97]
def ridge(M,y):
    return np.clip(np.linalg.solve(M.T@M+np.eye(M.shape[1]),M.T@y),-.15,.15)
def worker(slot):
    sys.path.insert(0,'phase14/fitting')
    from physical import Cell,steps
    c=Cell();c.sim.steps=20
    x=steps([.55,1.1,.275,.825,1.375])
    z=dict(np.load(R/'jac/30-0-default-0.025-0.001.npz'))
    for i in range(slot,32,2):
        p=np.load(R/f'input/30-{i}.npz')['truth']
        eps=np.random.default_rng(166000+i).normal(size=256)
        for k in [30,10,20]:
            for seed in seeds if k!=30 else [0]:
                f=C/f'masked-{i}-{k}-{seed}.csv'
                if f.exists():continue
                guard()
                ids=np.arange(k) if seed==0 else np.random.default_rng(seed).permutation(30)[:k]
                true=np.full(30,.5);true[ids]=p[ids]
                y=c.solve(true,x)
                if k==30:np.testing.assert_allclose(y,np.load(R/f'jac/30-{i}-truth-0.025-0.001.npz')['y'],atol=1e-5,rtol=0)
                M=z['J'][ids,:2].reshape(k,-1).T
                V=np.linalg.svd(M,full_matrices=False)[2][-k//2:]
                rows=[]
                for noise in (0,1):
                    observed=y[:2].flatten()+noise*eps
                    m=M.copy();a=np.zeros(k);v=z['y'][:2].flatten()
                    trials=[]
                    for j in range(4):
                        guard()
                        u=ridge(m,observed-v+m@a)
                        if j==0 and k==30:
                            for s in seeds[1:]:
                                perm=np.random.default_rng(s).permutation(30)
                                np.testing.assert_allclose(u[perm],ridge(m[:,perm],observed-v),rtol=0,atol=1e-6)
                        q=np.full(30,.5);q[ids]+=u/.3
                        fitted=c.solve(q,x[:2]).flatten()
                        loss=np.sum((fitted-observed)**2)+u@u
                        trials.append((loss,u,q))
                        step=u-a
                        if step@step>1e-20:m+=np.outer(fitted-v-m@step,step)/(step@step)
                        a,v=u,fitted
                    best=int(np.argmin([t[0] for t in trials]))
                    for name,index in [('ridge',0),('broyden',best)]:
                        _,u,q=trials[index]
                        e=u-.3*(p[ids]-.5)
                        out=c.solve(q,x[2:])
                        rows.append(dict(i=i,k=k,seed=seed,noise=noise,method=name,chosen=index,mae=np.mean(abs(e)),num=np.sum((V@e)**2),den=e@e,**{f'loss{j}':trial[0] for j,trial in enumerate(trials)},**metrics(y[2:],out,.5,True)))
                write(f,rows)
        print(i,flush=True)
def summarize():
    import pandas as pd
    from intervals import ci
    df=pd.concat([pd.read_csv(f) for f in sorted(C.glob('masked-*.csv'))])
    assert len(df)==32*13*4
    df.to_csv(P/'masked.csv',index=False)
    w=np.random.default_rng(161).multinomial(32,np.ones(32)/32,5000)
    rows=[]
    for (k,seed,noise),g in df.groupby(['k','seed','noise']):
        assert len(g)==64
        a,b=[g[g.method==m].sort_values('i') for m in ['ridge','broyden']]
        def fraction(x):return x.num.sum()/x.den.sum()
        def boot(x):return (w@x.num.values)/(w@x.den.values)
        for col in ['fraction','mae','rmse','rel','f1_1','f1_0.5']:
            if col=='fraction':
                ref,est=fraction(a),fraction(b)
                delta=est-ref;lo,hi=np.quantile(boot(b)-boot(a),[.025,.975]);n=32
            else:
                diff=b[col].values-a[col].values
                n=np.isfinite(diff).sum()
                ref,est=a[col].mean(),b[col].mean()
                delta,lo,hi=ci(diff)
            rows.append(dict(k=k,seed=seed,noise=noise,metric=col,n=n,ridge=ref,broyden=est,delta=delta,lo=lo,hi=hi))
    write(P/'masked_diff.csv',rows)
if __name__=='__main__':
    if 'SLOT' in os.environ:worker(int(os.environ['SLOT']))
    else:summarize()
