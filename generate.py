import multiprocessing as mp
from scipy.stats import qmc
from simulate import *

def design():
    for j,(name,count) in enumerate(dict(train=256,val=40,cal=48,id=48,timing=32,
                                         double=32,extra=32,seed=48).items()):
        x=qmc.LatinHypercube(4,seed=123+(3 if name=='seed' else j)).random(count)
        for i,(a,b,t,d) in enumerate(x):
            yield name,i,.6+.8*a+(.8 if name=='extra' else 0),.6+.8*b,22+8*t+(13 if name=='timing' else 0),47+10*d,1000000+10000000*j+4096*i,int(name=='double')
    for k,dist in enumerate([52.,32.]):
        for i,(a,b) in enumerate(np.ndindex(8,8)):
            yield 'grid'+str(k),i,.65+.1*a,.65+.1*b,26.,dist,99999,0

def run(row):
    name,i,*params=row
    path=Path(f'data/{name}_{i}.npz')
    if path.exists():
        with np.load(path) as f:
            assert np.array_equal(f['params'],params) and np.isfinite(f['y']).all()
            return float(f['seconds'])
    result=simulate(*params)
    tmp=path.with_suffix('.partial.npz')
    np.savez(tmp,params=params,**result)
    tmp.replace(path)
    return result['seconds']

if __name__=='__main__':
    start=time.perf_counter()
    rows=list(design())
    Path('data/manifest.json').write_text(json.dumps(rows,indent=1))
    with mp.get_context('spawn').Pool(6,maxtasksperchild=130) as pool:
        for i,v in enumerate(pool.imap(run,rows)):
            if i%32==0: print(json.dumps(dict(index=i,seconds=v,wall=time.perf_counter()-start)),flush=True)
    print(json.dumps(dict(wall=time.perf_counter()-start)))
