"""Independent nested ring benchmark. Simulator events only enter diagnostics."""
from base import cfg,guard,path,save,log,sys,stimulus,run
import numpy as np
from time import perf_counter
import csv
initial=np.array(cfg['coupling'])
def setup(mod,name):
    mod.D,scale=cfg['protocols'][name]
    cfg['coupling']=(initial*scale).tolist()
def delivered(x,y):
    z=x.copy()
    for j in range(len(x)):
        times=np.flatnonzero(np.diff(np.r_[False,y[j]>=0].astype(int))==1)+delay
        z[(j+1)%len(x),1+j%2,times[times<y.shape[-1]]]+=cfg['coupling'][j%2]
    return z
def generate(n):
    global delay
    import sim
    cells=[sim.Cell(j) for j in range(n)]
    for i in range(cfg['splits']['pair']):
        guard()
        f=path(f'n{n}',i)
        if f.exists():continue
        x,p,_=map(np.stack,zip(*(stimulus('pair',i,j) for j in range(n))))
        d=dict(x=x,p=p)
        d['solo'],_=sim.solve(cells,x,p)
        for name in cfg['protocols']:
            setup(sim,name);delay=sim.D
            y,c=sim.solve(cells,x,p,True)
            z=delivered(x,y)
            np.testing.assert_array_equal(sim.solve(cells,z,p)[0],y)
            d[name]=y;d[name+'_s']=c
        save(f,lambda w:np.savez_compressed(w,**d))
    log('replayed',n=n,schedules=cfg['splits']['pair'])
if __name__=='__main__' and sys.argv[2]!='eval':generate(int(sys.argv[2]))
