from core import *
kind=os.environ['REGIME']
eng=Engine(kind)
train=np.load('phase12/fit_inputs.npz')['x'][:,5:7,0]/6+1
if kind=='basket':
    cutoff=json.loads((P/'cutoff.json').read_text())['threshold']
    old={(int(z['cell']),int(z['seed'])):[float(z['na']),float(z['k'])] for z in csv.DictReader(open('phase14/basket-inference_cases.csv')) if z['arm']=='gru'}
n=dict(speed=16,cal=128).get(kind,32)
rows=[]
for k in seeds+(settings if kind=='speed' else ['0.025']):eng.run(np.ones(2),k)
for i in range(n):
    path=C/f'{kind}-{i}.json'
    if not path.exists():
        a=truth(kind,i);y=eng.run(a)
        pred=np.stack([eng.run(a,s) for s in seeds])
        risk=float((pred.std(0).mean(1)/5+np.linalg.norm(train-a,axis=1).min()/np.sqrt(2)+np.exp(-abs(pred[0]).min(1)/5)).max())
        item=dict(cell=i,truth=a.tolist(),risk=risk,bias=[score(v,y) for v in pred])
        if kind=='speed':
            item['grid']={}
            for k in np.random.default_rng(i).permutation(settings):
                t=time.process_time();v=eng.run(a,k);sec=time.process_time()-t
                item['grid'][k]=dict(cpu=sec,**score(v,y))
            np.testing.assert_allclose(eng.run(a),y,atol=1e-5,rtol=0)
        if kind=='basket':
            item['same_estimate']=[score(eng.run(old[i,s],s),eng.run(old[i,s])) for s in seeds]
            item['route']=int(risk>cutoff)
        write(path,item)
    rows.append(json.loads(path.read_text()))
if kind=='speed':
    target=float(np.mean([b['rmse'] for r in rows for b in r['bias']]))
    grid={k:dict(median_cpu=float(np.median([r['grid'][k]['cpu'] for r in rows])),rmse=float(np.mean([r['grid'][k]['rmse'] for r in rows]))) for k in settings}
    best=min((k for k in settings if grid[k]['rmse']<=target),key=lambda k:grid[k]['median_cpu'])
    write(P/'matched.json',dict(gru=target,grid=grid,selected=best))
if kind=='cal':
    cutoff=max(q for q in [-1]+[r['risk'] for r in rows]+[1e99] if (1+sum(r['risk']<=q and r['bias'][0]['rmse']>5 for r in rows))/129<=.10)
    write(P/'cutoff.json',dict(threshold=cutoff))
write(P/(kind+'.json'),rows)
print(kind,len(rows),np.mean([b['rmse'] for r in rows for b in r['bias']]),flush=True)
