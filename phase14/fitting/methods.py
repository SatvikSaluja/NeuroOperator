from physical import *
sys.path.insert(0,'phase14/cache/deps')
import cma,torch
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtr
arms=['cma','bo','grad','evo','hybrid','abc']
def gp(x,y,candidates):
 def kernel(a,b):
    r=cdist(a,b)*np.sqrt(5)
    return (1+r+r*r/3)*np.exp(-r)
 k=kernel(x,candidates);mat=cho_factor(kernel(x,x)+1.e-6*np.eye(len(x)))
 y=(y-y.mean())/(y.std()+1e-9)
 mu=k.T@cho_solve(mat,y)
 sd=np.sqrt(np.maximum(1-(k*cho_solve(mat,k)).sum(0),1e-12))
 gain=y.min()-mu
 return gain*ndtr(gain/sd)+sd*np.exp(-.5*(gain/sd)**2)/np.sqrt(2*np.pi)
class Search:
 def __init__(self,a,d,seed):
    self.arm=a;self.d=d;self.seed=seed;self.r=np.random.default_rng(seed)
    self.j=0;self.history=[];self.es=None;self.abc=None
    self.neural=a in ('grad','evo','hybrid')
 def ask(self):
    j=self.j;d=self.d
    if not j:return np.vstack([np.full(d,.5),self.r.random((7,d))])
    if self.arm=='abc' and j<128:return self.r.random((8,d))
    if self.arm in ['abc','hybrid'] and j==128:
        if self.arm=='abc':self.abc=self.history[:8]
        a=self.history[0][1];self.history=[];self.es=None;self.neural=False
        return np.vstack([a,self.r.random((7,d))])
    if self.arm=='bo':
        data=self.history[:64]+sorted(self.history[64:],key=lambda e:-e[2])[:32]
        y,x,_=zip(*data);z=self.r.random((256,d))
        return z[np.argsort(-gp(np.array(x),np.array(y),z))[:8]]
    if self.arm=='grad':
        if j==8:
            self.a=torch.tensor(self.history[0][1],dtype=torch.float32,requires_grad=True)
            self.opt=torch.optim.Adam([self.a],lr=.01)
        return self.a.detach().numpy()[None].copy()
    if self.es is None:
        self.es=cma.CMAEvolutionStrategy(self.history[0][1],.2,{'bounds':[0,1],'seed':self.seed,'popsize':8,'verbose':-9,'randn':np.random.RandomState(self.seed).randn})
    return np.array(self.es.ask())
 def tell(self,x,y):
    if self.es is not None:self.es.tell(list(x),list(y))
    self.history.extend((float(v),u.copy(),self.j+i) for i,(u,v) in enumerate(zip(x,y)))
    self.history.sort(key=lambda e:e[0])
    if self.arm=='bo':self.history=self.history[:64]+sorted(self.history[64:],key=lambda e:-e[2])[:32]
    else:self.history=self.history[:8]
    self.j+=len(x)
 def gradient(self,fn):
    self.opt.zero_grad();loss=fn(self.a);loss.backward();self.opt.step()
    with torch.no_grad():self.a.clamp_(0,1)
    return [float(loss.detach())]
if __name__=='__main__':
 for arm in arms:
    a=Search(arm,10,48)
    while a.j<128:
        x=a.ask()
        if arm=='grad' and a.j:y=a.gradient(lambda u:((u-.7)**2).mean())
        else:y=((x-.7)**2).mean(1)
        a.tell(x,y)
    v=a.history[0][0]
    print(arm,v);assert v<.04
    if arm in ['hybrid','abc']:
        x=a.ask();a.tell(x,((x-.7)**2).mean(1))
        x=a.ask();a.tell(x,((x-.7)**2).mean(1))
        assert not a.neural
