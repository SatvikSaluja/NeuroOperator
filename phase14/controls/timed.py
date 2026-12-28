"""Run separately per regime; checkpoints contain no optimizer access to true gains."""
from core import *
kind=os.environ['REGIME']
slot=int(os.environ['SLOT'])
os.sched_setaffinity(0,{slot})
eng=Engine(kind)
matched=json.loads((P/'matched.json').read_text())['selected']
bounds=(.75,1.25) if kind=='outside' else (.85,1.15)
budgets=[60,300,900,3600] if kind=='long' else [10]
arms=['hybrid','random_init','coarse_init','solver','random','gru']
if kind=='outside':arms.append('matched')
out=C/'timed'/kind
out.mkdir(parents=True,exist_ok=True)
def guard():
    if time.time()>=1800316800 or Path('phase14/controls/STOP').exists():raise SystemExit(75)
    for b in Path('/sys/class/power_supply').glob('BAT*/capacity'):
        if int(b.read_text())<35 and (b.parent/'status').read_text().strip()=='Discharging':raise SystemExit(75)

def optimize(arm,i,s,y,path):
    rng=np.random.default_rng([s,i])
    init=arm in ('hybrid','coarse_init','random_init')
    state=dict(wall=0.,cpu=0.,top=[],j=0,stage=init,events=[],snap=[],calls={})
    if path.exists():
        state=json.loads(path.read_text())
        rng.bit_generator.state=state['rng']
    wall0=time.perf_counter()-state['wall']
    cpu0=time.process_time()-state['cpu']
    last=state['wall']
    while len(state['snap'])<len(budgets):
        if state['wall']-last>=30:
            state['rng']=rng.bit_generator.state
            write(path,state);guard();last=state['wall']
        start=np.ones(2)
        if state['stage'] and state['wall']>=.5:
            start=np.array(state['top'][0][1])
            state.update(stage=False,top=[],j=0)
        stage=state['stage']
        rnd=arm=='random' or (stage and arm=='random_init')
        k='0.025'
        if arm=='gru' or (stage and arm=='hybrid'):k=s
        if arm=='matched':k=matched
        if stage and arm=='coarse_init':k='0.1'
        j=state['j']
        if j==0 and not rnd:a=start
        elif rnd or j<4 or (j+1)%5==0:a=rng.uniform(*bounds,2)
        else:
            a=np.clip(np.asarray(state['top'][rng.integers(len(state['top']))][1])+rng.normal(0,.04 if j%2 else .01,2),*bounds)
        loss=float(np.mean((eng.run(a,k)-y)**2))
        wall=time.perf_counter()-wall0
        cpu=time.process_time()-cpu0
        while len(state['snap'])<len(budgets) and wall>budgets[len(state['snap'])]:
            if not state['top']:raise RuntimeError('budget before first accepted proposal')
            state['snap'].append(dict(budget=budgets[len(state['snap'])],cpu=state['cpu'],wall=state['wall'],calls=state['calls'].copy(),a=state['top'][0][1]))
        if len(state['snap'])==len(budgets):break
        if not state['top'] or loss<state['top'][0][0]:
            state['events'].append([wall,cpu,a.tolist()])
        state['top']=sorted(state['top']+[[loss,a.tolist()]],key=lambda v:v[0])[:4]
        label='gru' if k==s else k
        state['calls'][label]=state['calls'].get(label,0)+1
        state.update(j=j+1,cpu=time.process_time()-cpu0,wall=time.perf_counter()-wall0)
    state['rng']=rng.bit_generator.state
    write(path,state)
    return state

def replay(state,i,s,arm,a,y):
    events=[]
    for wall,cpu,v in state['events']:
        m=score(eng.run(v),y)
        events.append(dict(wall=wall,cpu=cpu,a=v,mae=float(np.abs(v-a).mean()),**m))
    for r in state['snap']:
        r.update(cell=i,seed=s,arm=arm,mae=float(np.abs(r['a']-a).mean()),**score(eng.run(r['a']),y))
        for metric,cut in [('mae',.01),('rmse',2.)]:
            hits=[e['cpu'] for e in events if e['wall']<=r['budget'] and e[metric]<=cut]
            r['hit_'+metric]=int(bool(hits))
            r['time_'+metric]=min(hits,default=r['cpu'])
    return dict(rows=state['snap'],events=events)
for k in seeds+['0.1',matched,'0.025']:eng.run(np.ones(2),k)
for s in seeds:
    for i in range(slot,32,8):
        guard()
        a=truth(kind,i)
        y=eng.run(a)
        for arm in np.random.default_rng([i,s]).permutation(arms):
            guard()
            path=out/f'{i}-{s}-{arm}.json'
            if path.exists():continue
            state=optimize(arm,i,s,y,path.with_suffix('.checkpoint'))
            write(path,replay(state,i,s,arm,a,y))
            print(path,flush=True)
