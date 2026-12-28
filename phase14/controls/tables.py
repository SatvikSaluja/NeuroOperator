import csv,json,os
from pathlib import Path
import numpy as np
from collections import defaultdict
P=Path('phase14/controls')
C=Path('phase14/cache/control')
seeds=[11,29,67]
basic=['mae','rmse','relative','F1','F05']
eff=['time_mae','hit_mae','time_rmse','hit_rmse']
pairs=[]
summaries=[]
def save(name,rows):
    if not rows:return
    f=P/name
    with f.with_suffix('.tmp').open('w') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    f.with_suffix('.tmp').replace(f)
def boot(x,alpha=.05,seed=144):
    x=np.asarray(x)
    if not len(x):return [None]*3
    ix=np.random.default_rng(seed).integers(len(x),size=(5000,len(x)))
    return [x.mean(),*np.quantile(x[ix].mean(1),[alpha/2,1-alpha/2])]
def compare(study,budget,metric,ids,seed,arm,x,ref=None,y=None,primary=False,margin=None):
    x=np.asarray(x,float)
    assert len(set(ids))==len(ids)==len(x)
    mask=np.isfinite(x)
    m,l,h=boot(x[mask])
    if ref is None or study.startswith(("basket-routing","Allen-")):
        summaries.append(dict(study=study,budget=budget,metric=metric,method=arm,cells=len(x),defined=int(mask.sum()),seeds=seed,estimate=m,low=l,high=h))
    if ref is None:return
    y=np.asarray(y,float)
    mask &= np.isfinite(y)
    d=(x-y)[mask]
    alpha=(1/60 if study.startswith('original') else .0125) if primary else .05
    m,l,h=boot(d,alpha,13 if study.startswith('original') else 144)
    losses=(d<0 if metric.startswith(('F','hit_','coverage')) else d>0)
    status=''
    if margin and len(d)==len(ids):
        status='equivalent' if l>-margin and h<margin else ('hybrid lower' if h<0 else 'hybrid higher' if l>0 else 'unresolved')
    pairs.append(dict(study=study,budget=budget,metric=metric,method=arm,comparator=ref,cells=len(ids),defined=len(d),seeds=seed,
        estimate=m,low=l,high=h,level=1-alpha,classification='preregistered primary' if primary else 'exploratory',
        match=status,losses=int(losses.sum()),lost_cells=' '.join(map(str,np.asarray(ids)[mask][losses]))))
def grouped(rows,study,metrics,expected):
    groups=defaultdict(dict)
    for row in rows:
        group=groups[str(row['budget']),row['arm']]
        key=(int(row['cell']),int(row['seed']))
        assert key not in group
        group[key]=row
    keys=[(i,s) for i in range(32) for s in seeds]
    for b in sorted({k[0] for k in groups}):
        arms=[a for t,a in groups if t==b]
        assert len(arms)==expected
        for a in arms:assert set(groups[b,a])==set(keys)
        for metric in metrics:
            def get(a):
                return np.asarray([groups[b,a][key][metric] for key in keys],float).reshape(32,3).mean(1)
            for a in arms:
                compare(study,b,metric,list(range(32)),'11 29 67',a,get(a))
                if a=='hybrid':continue
                compare(study,b,metric,list(range(32)),'11 29 67','hybrid',get('hybrid'),a,get(a),
                  study=='original-long' and a=='solver' and b=='3600s' and metric=='mae',
                  dict(mae=.005,rmse=.25).get(metric) if study.startswith('rerun') else None)
def diagnostic(kind):
    f=P/(kind+'.json')
    if not f.exists():return
    rows=json.loads(f.read_text())
    for key in ['bias']+(['same_estimate'] if kind=='basket' else []):
        for k in basic[1:]:
            x=[np.mean([b[k] for b in z[key]]) for z in rows]
            compare(kind+'-'+key,'forward',k,list(range(32)),'11 29 67','gru',x)
    if kind=='basket':
        route=np.array([r['route'] for r in rows])
        rmse=np.array([r['bias'][0]['rmse'] for r in rows])
        print('basket routed',sum(route),'of',len(route),'covered',sum((rmse<=5)|(route==1)))
        for m in ['coverage','calls']:
            get=lambda a: ((rmse<=5)|(a==1)).astype(float) if m=='coverage' else a
            for ref,val in [('never',0),('always',1)]:
                compare('basket-routing','forward',m,list(range(32)),'11','policy',get(route),ref,get(np.full(32,val)))
def main():
    for k in ['long','outside','basket']:
        diagnostic(k)
        rows=list(csv.DictReader(open(f'phase14/{k}-inference_cases.csv')))
        for r in rows:
            for v,x in [('F1','hit'),('F05','half')]:r[v]=float(r[x])/float(r['den']) if float(r['den']) else None
        grouped(rows,'original-'+k,basic,4)
        new=[r for f in sorted((C/'timed'/k).glob('*.json')) for r in json.loads(f.read_text())['rows']]
        n=7 if k=='outside' else 6
        if len(new)==96*n*(4 if k=='long' else 1):
            grouped(new,'rerun-'+k,basic+eff,n)
            save('timed-'+k+'.csv',new)
    save('comparison.csv',pairs)
    save('summary.csv',list({tuple(v.values()):v for v in summaries}.values()))
    print('comparisons',len(pairs))
if __name__=='__main__':main()
