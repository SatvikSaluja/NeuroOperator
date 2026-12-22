"""Fixed-pulse control. Independent draws without centering on case-specific thresholds."""
from base import root,sys,np,save,T,guard,load,cfg
d=root/'onset-v1'
def generate():
    from sim import Cell,solve
    cells=[Cell(0),Cell(1)]
    for i in range(256):
        guard()
        f=d/'data'/f'{i}.npz'
        if f.exists():continue
        r=np.random.default_rng([83077,i])
        p=r.uniform(.85,1.15,(2,4))
        x=np.zeros((2,3,T))
        x[:,0,12:112]=r.uniform([.14,.03],[.165,.075])[:,None]
        y,cost=solve(cells,x,p)
        save(f,lambda w:np.savez_compressed(w,x=x,p=p,y=y,cost=cost))
if __name__=='__main__' and sys.argv[2]=='generate':
    (d/'data').mkdir(exist_ok=True)
    generate()
