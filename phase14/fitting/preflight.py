import run
from run import *
if __name__=='__main__':
 initialize()
 x=steps([.55,1.1]);y=run.neuron.solve(np.full(20,.5),x)
 with ProcessPoolExecutor(7,mp_context=mp.get_context('spawn'),initializer=initialize) as pool:
    for neural in [False,True]:
        a=np.full(20,.5);v=evaluate(a,x,y,False,neural)
        jobs=[pool.submit(worker,a,x,y,False,neural) for _ in range(7)]
        for f in jobs:np.testing.assert_allclose(f.result()[0],v,atol=1e-7)
    for arm in arms:
        alg=Search(arm,20,55)
        for j in range(20):
            a=alg.ask()
            if arm=='grad' and alg.j:vals=alg.gradient(lambda p:((predict(p,x)-torch.FloatTensor(y))**2).mean())
            else:vals=[evaluate(u,x,y,False,alg.neural) for u in a]
            alg.tell(a,vals)
            if j==17:alg=pickle.loads(pickle.dumps(alg))
            assert np.isfinite(vals).all()
        print(arm,'preflight passed',flush=True)
