from evaluate import *

def compare(label,x,y):
    print(label,'means, difference, paired CI',x.mean(),y.mean(),(x-y).mean(),ci(x-y))

def read(k):
    return np.stack([np.load(f'data/{k}_{i}.npz')['y'][:,:320:4] for i in range(48)])

def main():
    d=load()
    pred=np.load(O/'pred.npz')
    fixed=np.load(O/'fixed.npz')
    post=np.load(O/'posterior.npz')
    for k in ['id','fine','timing','extra','double']:
        y=d['id' if k=='fine' else k][1][:,:,::1 if k=='fine' else 2]
        def e(n):
            return metrics(pred[n+'_'+k].mean(0),y)['rel']
        for n in ['ridge','mlp','blind']:
            compare(k+' FNO vs '+n,e('fno'),e(n))
    m=metrics(fixed['fno'],fixed['truth'])
    compare('fixed FNO vs MLP',m['rel'],metrics(fixed['mlp'],fixed['truth'])['rel'])
    for i in np.flatnonzero((m['rel']<.25)&(m['latency']>2)):
        print('latency failure',i,m['rel'][i],m['latency'][i])
    for split in ['grid','off']:
        for k in ['layers','both','dense']:
            compare(split+' '+k+' vs single',post[split+'_'+k+'_hnn'],post[split+'_single_hnn'])
        compare(split+' both vs dense',post[split+'_both_hnn'],post[split+'_dense_hnn'])
    reps=np.stack([read(k) for k in ['id','seed']+['rep'+str(j) for j in range(6)]])
    y=reps.sum(2)
    print('variance fraction',np.mean(y.var(0,ddof=1))/np.mean(y*y))
    for n in ['mean','ridge','fno','film','blind']:
        q=pred[n+'_id'].mean(0)
        print('trial averaging',n,[metrics(q,reps[:j].mean(0))['rel'].mean() for j in [1,2,4,8]],
              'single MSE',np.mean((q.sum(1)-y)**2),'noise',np.mean(y.var(0,ddof=1)))
    with torch.no_grad():
        scores=[]
        for k in ['cal','id']:
            x=features(d[k][0])
            ensemble=[restore('fixedfno',s)[:2] for s in seeds]
            z=np.stack([(model(x)*scale).numpy().sum(1) for model,scale in ensemble])
            scores.append(abs(z.mean(0)-read('fixed'+k).sum(1)).max(1))
        r=threshold(scores[0],.9)
        print('fixed radius coverage',r,(scores[1]<=r).mean())
    for k in ('cal','id'):
        print('peak',k,np.median(abs(read(k).sum(1)).max(1)))
    secs=np.hstack([v[2] for v in d.values()])
    print('simulation sum mean median maxrss',secs.sum(),secs.mean(),np.median(secs),max(v[3].max() for v in d.values()))
    print('train val cal simulation cost',sum(d[k][2].sum() for k in ['train','val','cal']))
    print('training total',sum(float(r['train_s']) for r in csv.DictReader(open(O/'profile.csv'))))
    print('total simulator seconds',sum(float(np.load(f)['seconds']) for f in Path('data').glob('*.npz')))
if __name__=='__main__':
    main()
