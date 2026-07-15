"""Post hoc common-random-number control with unchanged split membership."""
import sys
from pathlib import Path

if __name__=='__main__' and sys.argv[1]=='simulate':
    import generate as g
    rows=[('fixed'+k,i,a,b,p,d,99999,r) for k,i,a,b,p,d,s,r in g.design()
          if k in ['train','val','id']]
    start=g.time.perf_counter()
    Path('data/fixed.json').write_text(g.json.dumps(rows,indent=1))
    with g.mp.get_context('spawn').Pool(6) as pool:
        print(sum(pool.map(g.run,rows)),g.time.perf_counter()-start)
elif __name__=='__main__':
    from evaluate import *
    data={}
    for k in ['train','val','id']:
        files=[np.load(f'data/{label}_{i}.npz') for label,i,*p in json.loads(
            Path('data/fixed.json').read_text()) if label=='fixed'+k]
        data[k]=(np.stack([f['params'] for f in files]),np.stack([f['y'][:,:320:2] for f in files]))
        for f in files: f.close()
    results=[]
    raw={}
    for name in ['mean','ridge','mlp','fno','blind']:
        if name in ['mean','ridge']:
            q=base(data,name)[0]['id']
        else:
            preds=[]
            for seed in seeds:
                key='fixed'+name
                fit(key,seed,data)
                model,scale,_=restore(key,seed)
                with torch.no_grad():
                    preds.append((model(inputs(key,data['id'][0]))*scale).numpy())
            q=np.mean(preds,0)
        raw[name]=q
        y=data['id'][1][:,:,::2]
        m=metrics(q,y)
        lo,hi=ci(m['rel'])
        results.append(dict(model=name,**{k:v.mean() for k,v in m.items()},lo=lo,hi=hi,
                            good=int(sum(m['rel']<.25)),miss=int(sum((m['rel']<.25)&(m['latency']>2)))))
    np.savez(O/'fixed.npz',truth=y,**raw)
    table('fixed.csv',results)
