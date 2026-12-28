from methods import *
from net import Net
import json,pickle,time,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
D=C/'jobs';D.mkdir(exist_ok=True)
budgets=[60,300,900,3600]
clock=time.process_time
def initialize():
 global neuron,m
 torch.set_num_threads(1)
 neuron=Cell()
 m=Net()
 j,w,_=torch.load(C/'base.pt',weights_only=False)
 assert j==30000
 m.load_state_dict(w);m.eval().requires_grad_(False)
def adjust(v,y):
 return v-v[:,:16].mean(1,keepdims=True)+y[:,:16].mean(1,keepdims=True)
def predict(p,x):
 a=torch.nn.functional.pad(p,(0,30-p.numel()),value=.5)
 return m(a.expand(len(x),-1),torch.FloatTensor(x))*30-65
def evaluate(a,x,y,real,neural):
 v=predict(torch.FloatTensor(a),x).numpy() if neural else neuron.solve(a,x)
 if real:v=adjust(v,y)
 return np.mean((v-y)**2)
def worker(*args):
 t=clock();v=evaluate(*args)
 return v,clock()-t
def atomic(f,z):
 g=f.with_suffix('.tmp')
 with g.open('wb') as w:pickle.dump(z,w)
 g.replace(f)
def fit(pool,cores,task,i,arm,cap=3600):
 guard()
 stem=f'{cores}-{task}-{i}-{arm}'
 path=D/(stem+'.npz');ck=D/(stem+'.pkl')
 if path.exists():return
 real=task=='real'
 d=20 if real else int(task)
 if real:
    with np.load(C/f'{i}.npz') as z:x,y=z['x'][:2],z['y'][:2]
    truth=np.full(d,np.nan)
 else:
    truth=np.random.default_rng(143000+i).random(d)
    x=steps([.55,1.1]);y=neuron.solve(truth,x)
 alg=Search(arm,d,100000+i)
 cpu=wall=calls=0
 rows={};hit=None
 if ck.exists():
    alg,cpu,wall,calls,rows,hit=pickle.load(ck.open('rb'))
 t=clock();w=time.monotonic();base=cpu;start=wall;child=0;last=cpu
 power_check=w+10 if os.getenv("DELL_POWER") else None
 def record(k):
    if not alg.history:raise ValueError('no candidate at budget')
    group=np.stack([e[1] for e in alg.history])
    rows[k]=dict(cpu=cpu,wall=wall,calls=calls,n=alg.j,fit=alg.history[0][0]**.5,hit=hit,
        estimate=group[0],low=group.min(0),high=group.max(0),neural=alg.neural)
 while cpu<cap:
    # Keep previous completed population for budgets crossed during a batch.
    prev=(alg.history,alg.j,alg.neural)
    a=alg.ask()
    if arm=='grad' and alg.j:
        def loss(p):
            v=predict(p,x)
            if real:v=v-v[:,:16].mean(1,keepdim=True)+torch.FloatTensor(y[:,:16].mean(1,keepdims=True))
            return (v-torch.FloatTensor(y)).square().mean()
        vals=alg.gradient(loss)
    elif pool:
        pending=[pool.submit(worker,u,x,y,real,alg.neural) for u in a[1:]]
        vals=[evaluate(a[0],x,y,real,alg.neural)]
        for fut in pending:
            val,seconds=fut.result();child+=seconds;vals.append(val)
    else:vals=[evaluate(u,x,y,real,alg.neural) for u in a]
    if pool and os.getenv("HOST_ROLE")=="adam" and not alg.j:pool.shutdown();pool=None
    nextcpu=base+clock()-t+child
    for b in budgets:
        if cpu<b<=nextcpu:
            active=alg.neural
            alg.history,alg.j,alg.neural=prev
            record(str(b))
            alg.neural=active
            if alg.j==128 and arm in ('abc','hybrid'):alg.history=[]
    if nextcpu>=cap:break
    alg.tell(a,vals)
    if not alg.neural:calls+=len(a)
    cpu=base+clock()-t+child;wall=start+time.monotonic()-w
    if hit is None and min(vals)<(64 if real else 4) and not alg.neural:hit=cpu
    for b in budgets:
        if cpu>=b and str(b) not in rows:record(str(b))
    if calls in (128,256):record(f'calls{calls}')
    low=False
    if power_check is not None and time.monotonic()>=power_check:
        from power14 import power_state
        low=power_state()=="pause"
        power_check=time.monotonic()+10
    if cpu-last>=60 or low:
        atomic(ck,(alg,cpu,wall,calls,rows,hit))
        if low:
            from power14 import wait_for_power
            w+=wait_for_power(latched=True)
        else:
            w+=guard() or 0
        last=cpu
 if cap<3600:return
 if real:
    with np.load(C/f'{i}.npz') as z:x,y=z['x'][2:],z['y'][2:]
 assert all(str(b) in rows for b in budgets)
 result=dict(truth=truth,y=y)
 for k,r in rows.items():
    a=r['estimate'];v=neuron.solve(a,x)
    result[k]=adjust(v,y) if real else v
    if r['neural']:
        v=predict(torch.FloatTensor(a),x).numpy()
        result['net'+k]=adjust(v,y) if real else v
    for key,value in r.items():result[k+'_'+key]=np.nan if value is None else value
 with path.with_suffix('.tmp').open('wb') as g:np.savez_compressed(g,**result)
 path.with_suffix('.tmp').replace(path)
 print(stem,flush=True)
def main():
 cores=int(os.environ['CORES']);rank=int(os.getenv('RANK','0'))
 workers=int(os.getenv('FIT_WORKERS','8'))
 cpus=sorted(os.sched_getaffinity(0))
 assert 8<=workers<=min(12,len(cpus))
 if cores==1:
    assert 0<=rank<workers
    os.sched_setaffinity(0,{cpus[(rank+8)%len(cpus)]})
 else:os.sched_setaffinity(0,cpus[:8])
 pool=ProcessPoolExecutor(7,mp_context=mp.get_context('spawn'),initializer=initialize) if cores==8 else nullcontext()
 initialize()
 with pool as po:
    panel=[z['cell'] for z in json.load(open(P/'sweeps.json')) if z['eligible']]
    for tasks,methods in [(['20','real'],['cma','hybrid','abc']),(['20','real'],['bo','grad','evo']),(['10','30'],arms)]:
        for task in tasks:
            cases=panel if task=='real' else range(32)
            for pos,i in enumerate(cases):
                if cores==1 and pos%workers!=rank:continue
                for a in np.random.default_rng(i).permutation(methods):fit(po,cores,task,i,str(a))
if __name__=='__main__':main()
