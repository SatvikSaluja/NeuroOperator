"""Isolated control, coupled reference and independent event replay."""
from feedback_data import incoming,generate
from base import cfg,np,guard,path,save,log,sys,T
import sim
from time import perf_counter
def run():
    cells=[sim.Cell(j) for j in range(16)]
    for i in range(cfg['splits']['ring']):
        guard()
        f=path('ring',i)
        if f.exists():continue
        x,p,_=map(np.stack,zip(*(sim.stimulus('pair',4096+i*16+(i+j)%4+4*(j//4),j) for j in range(len(cells)))))
        solo,_=sim.solve(cells,x,p)
        y,t=sim.solve(cells,x,p,True)
        z=incoming(y,4,np.array(cfg['coupling']))
        np.testing.assert_array_equal(y,sim.solve(cells,x+z,p)[0])
        save(f,lambda w:np.savez_compressed(w,x=x,p=p,solo=solo,y=y,z=z,elapsed=t))
    log('ring',n=cfg['splits']['ring'])
if __name__=='__main__':
    if sys.argv[2]=='pair':generate('pair')
    else:run()
