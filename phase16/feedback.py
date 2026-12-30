"""Response-dependent HH experiment. Acquisition never receives truth, evaluation labels or unselected traces."""
from design import C,P,params,drives,basis,order,gain,guard,fixed,metrics,write,simulate
from scipy.optimize import least_squares
import ctypes as ct
from functools import lru_cache
import numpy as np
import sys,time
K=32
prior=1600*np.eye(3)
clock=time.process_time

@lru_cache(None)
def solver():
    lib=ct.CDLL(str(C/'feedback.so'))
    fn=lib.run
    fn.argtypes=[np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')]*3+[ct.c_int]
    fn.restype=None
    return fn

X=drives('hh')
def sim(p,idx):
    y=np.empty((len(idx),128))
    solver()(np.ascontiguousarray(p,dtype=float),X[list(idx)],y,len(idx))
    if not np.isfinite(y).all():raise ValueError('nonfinite voltage')
    return y

def new_center(i):
    rng=np.random.default_rng(16200000+i)
    a=rng.uniform(.2,.8,3)
    return a,a+rng.uniform(-.025,.025,3)

@lru_cache(None)
def bank():
    centers=np.stack([params('hh',i)[0] for i in range(64)])
    mats=np.stack([np.load(C/f'hh-{i}.npz')['F'][:K+1] for i in range(64)])
    return centers,mats

def propose(p,used):
    centers,mats=bank()
    w=(.01+np.sum((centers-p)**2,axis=1))**-2
    F=np.einsum('b,bijk->ijk',w/w.sum(),mats)
    B=prior+F[used].sum(0)
    cost=np.trace(np.linalg.inv(B+F),axis1=-2,axis2=-1)
    cost[used]=np.inf
    return int(cost.argmin())

def rollout(a,read,mode,seq,limit=8):
    ids=[];measurements=[];p=a.copy()
    failed=queries=0;cpu=select=0.
    for step in range(limit+1):
        guard()
        t=clock()
        j=0 if step==0 else (int(seq[step-1]) if seq is not None else propose(p if mode=='adaptive' else a,ids))
        select+=clock()-t
        assert j not in ids and 0<=j<=K
        ids.append(j)
        measurements.append(read(j))
        y=np.stack(measurements)
        def residual(q):
            nonlocal queries
            queries+=len(ids)
            return np.r_[(sim(q,ids)-y).ravel(),40*(q-a)]
        t=clock()
        result=least_squares(residual,p,method='trf',bounds=(0,1),max_nfev=12)
        cpu+=clock()-t
        failed+=int(not result.success)
        p=result.x
        if step in (1,2,4,8):
            yield ids.copy(),p.copy(),queries,failed,cpu,select

def study(i,baseline):
    f=C/f'feedback-{i}.csv'
    if f.exists():return
    guard()
    a,b=new_center(i)
    eps=np.random.default_rng(16300000+i).normal(size=(K+1,128))
    def read(j):return sim(b,[j])[0]+eps[j]
    if i in (0,127):
        check=simulate('hh',np.tile(b,(K+1,1)),X[:K+1],.5)
        np.testing.assert_allclose(sim(b,range(K+1)),check,atol=1e-5,rtol=0)
    rows=[]
    # Finish the learned and fixed policies before computing the numerical comparator.
    assignments={'adaptive':None,'frozen':None,'random':np.random.default_rng(16400000+i).permutation(K)+1,'fixed':baseline[1],'single':[baseline[0]]}
    paths={mode:list(rollout(a,read,mode,seq,1 if mode=='single' else 8)) for mode,seq in assignments.items()}
    tick=clock()
    J=np.stack([(sim(a+h,range(K+1))-sim(a-h,range(K+1)))/.002 for h in .001*np.eye(3)],-1)
    F=J.transpose(0,2,1)@J
    B,V=basis(F)
    jac_time=clock()-tick
    timing={}
    for mode in ('projected','D','A','E','schur'):
        tick=clock()
        seq=order(B,V,F[1:],mode,K)
        timing[mode]=clock()-tick
        paths[mode]=list(rollout(a,read,mode,seq))
    chirp=sim(b,[-1])
    l,r=np.triu_indices(K,1)
    best={1:gain(B,V,F[1:]).max(),2:gain(B,V,F[l+1]+F[r+1]).max()}
    for ids,*_ in paths['projected'][2:]:
        best[len(ids)-1]=gain(B,V,F[ids[1:]].sum(0))
    paths['fixed'][0]=paths.pop('single')[0]
    for mode,path in paths.items():
        for ids,p,calls,failed,seconds,choose_s in path:
            count=len(ids)-1
            err=p-b
            ids0=paths['frozen'][[1,2,4,8].index(count)][0]
            rows.append(dict(i=i,method=mode,count=count,ids=' '.join(map(str,ids)),changed=int(ids!=ids0),mae=abs(err).mean(),parameter_rmse=np.sqrt(err@err/3),weak=np.linalg.norm(err@V),regret=best[count]-gain(B,V,F[ids[1:]].sum(0)),fit_calls=calls,design_calls=6*(K+1) if mode in timing else 0,fit_s=seconds,design_s=choose_s+timing.get(mode,0)+(jac_time if mode in timing else 0),failed=failed,**metrics(chirp,sim(p,[-1]),.5,True)))
    write(f,rows)
    print(i,flush=True)

if __name__=='__main__':
    import pandas as pd
    from summary import paired
    if sys.argv[1]=='summary':
        df=pd.concat([pd.read_csv(C/f'feedback-{i}.csv') for i in range(128)])
        assert len(df)==128*4*9 and not df.duplicated(['i','method','count']).any()
        cols=['mae','parameter_rmse','weak','regret','rmse','rel','f1_1','f1_0.5']
        df.to_csv(P/'feedback.csv',index=False)
        df.groupby(['method','count'])[cols+['failed','fit_calls','design_calls','fit_s','design_s','changed']].mean().to_csv(P/'feedback_means.csv')
        for ref in ('frozen','fixed'):paired(df,['count'],'method',ref,cols,f'feedback_vs_{ref}.csv')
    else:
        baseline=fixed('hh',K)
        for i in range(int(sys.argv[1]),128,2):study(i,baseline)
