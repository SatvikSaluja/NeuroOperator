from train import *
import csv

def table(file,rows):
    with open(O/file,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def base(data,kind):
    def x(k):
        return sensors(features(data[k][0])).double().numpy()
    X=x('train')
    y=data['train'][1][:,:,::2].reshape(len(X),-1)
    mu=y.mean(0)
    Y=y-mu
    basis=np.linalg.svd(Y,full_matrices=False)[2][:8]
    if kind=='pca':
        Y=Y@basis.T@basis
    avg=X.mean(0)
    X=X-avg
    def pred(k,alpha):
        z=x(k)-avg
        if kind=='mean':
            return np.tile(mu,(len(z),1))
        return mu+z@np.linalg.solve(X.T@X+alpha*np.eye(X.shape[1]),X.T@Y)
    target=data['val'][1][:,:,::2].reshape(len(x('val')),-1)
    alpha=min([.01,.1,1,10,100],key=lambda a:np.mean((target-pred('val',a))**2))
    return {k:pred(k,alpha).reshape(-1,2,80) for k in data},alpha

def norm(x):
    return np.linalg.norm(x,axis=-1).clip(1e-14)

def corr(x,y):
    a=x-x.mean(-1,keepdims=True)
    b=y-y.mean(-1,keepdims=True)
    return (a*b).sum(-1)/norm(a)/norm(b)

def metrics(p,y):
    x,z=p.sum(1),y.sum(1)
    dt=80/x.shape[1]
    power=lambda q:abs(np.fft.rfft(q,axis=-1)[:,1:])**2
    a,b=power(x),power(z)
    peak=lambda q:abs(q).max(1)
    return dict(rel=norm(x-z)/norm(z),rmse=np.mean((x-z)**2,1)**.5,
        mae=abs(x-z).mean(1),r=corr(x,z),nrmse=norm(x-z)/norm(z-z.mean(1,keepdims=True)),
        L2=norm(p[:,0]-y[:,0])/norm(y[:,0]),L5=norm(p[:,1]-y[:,1])/norm(y[:,1]),
        peak=abs(peak(x)-peak(z))/peak(z),latency=abs(abs(x).argmax(1)-abs(z).argmax(1))*dt,
        power=abs(a.sum(1)/b.sum(1)-1),freq=abs(a.argmax(1)-b.argmax(1))*12.5,
        coupling=abs(corr(*p.transpose(1,0,2))-corr(*y.transpose(1,0,2))))

def ci(x):
    return np.percentile(np.random.default_rng(4).choice(x,(2000,len(x))).mean(1),[2.5,97.5])

def threshold(scores,level):
    k=int(np.ceil((len(scores)+1)*level))
    return np.sort(np.r_[scores,np.inf])[k-1]

def uq(pred,data,file='coverage.csv'):
    def values(k):
        q=pred[k].sum(2)
        y=data[k][1][:,:,::2].sum(1)
        s=q.std(0)
        score=np.max(abs(y-q.mean(0)),1)
        return score,norm(s),norm(y-q.mean(0))/norm(y)
    rows=[]
    for level in [.5,.8,.9,.95]:
        width=threshold(values('cal')[0],level)
        for k in ['id','timing','extra','double','seed']:
            score,risk,e=values(k)
            order=risk.argsort()
            rows.append(dict(level=level,split=k,radius=width,coverage=np.mean(score<=width),
                       risk25=e[order[:len(e)//4]].mean(),risk50=e[order[:len(e)//2]].mean(),
                       risk100=e.mean(),spread_error_r=np.corrcoef(risk,e)[0,1]))
    table(file,rows)

@torch.no_grad()
def main():
    data=load()
    report,profile,raw=[],[],{}
    for name in ['mean','ridge','pca']+names:
        if name in names:
            pred={}
            for seed in seeds:
                model,scale,info=restore(name,seed)
                for n in [1,32]:
                    x=inputs(name,data['id'][0][:n])
                    for _ in range(5): model(x)*scale
                    times=[]
                    for _ in range(50):
                        t=time.perf_counter()
                        model(x)*scale
                        times.append(time.perf_counter()-t)
                    info[f'us{n}']=np.median(times)*1e6/n
                profile.append(info)
                for k,(p,*_) in data.items():
                    for r in ([80,160] if k=='id' else [80]):
                        q=model(inputs(name,p,r))*scale
                        if q.size(-1)!=r:
                            q=upsample(q)
                        pred.setdefault('fine' if r==160 else k,[]).append(q.numpy())
            pred={k:np.stack(v) for k,v in pred.items()}
        else:
            t=time.perf_counter()
            d,alpha=base(data,name)
            print(name,alpha,time.perf_counter()-t)
            d['fine']=upsample(torch.tensor(d['id'])).numpy()
            pred={k:v[None] for k,v in d.items()}
        for k,q in pred.items():
            raw[name+'_'+k]=q
            y=data['id' if k=='fine' else k][1][:,:,::1 if k=='fine' else 2]
            m=metrics(q.mean(0),y)
            lo,hi=ci(m['rel'])
            individual=[metrics(v,y)['rel'].mean() for v in q]
            report.append(dict(model=name,split=k,**{key:v.mean() for key,v in m.items()},
                               lo=lo,hi=hi,seed_mean=np.mean(individual),seed_sd=np.std(individual)))
    table('forward.csv',report)
    table('profile.csv',profile)
    np.savez_compressed(O/'pred.npz',**raw)
    winner=min(names,key=lambda n:next(row['rel'] for row in report if row['model']==n and row['split']=='val'))
    print('validation selection',winner)
    (O/'winner').write_text(winner)
    uq({k:raw[winner+'_'+k] for k in data},data)
    uq({k:raw['fno_'+k] for k in data},data,'coverage_fno.csv')

def upsample(x):
    return torch.stack((x,(x+torch.cat([x[:,:,1:],x[:,:,-1:]],2))/2),3).flatten(2)

if __name__=='__main__':
    main()
