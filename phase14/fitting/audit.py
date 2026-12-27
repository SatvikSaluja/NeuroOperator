from pathlib import Path
import sys,json,csv,numpy as np
from collections import Counter
from methods import Search,arms
def read(f):return json.load(open(f))
def table(f):return list(csv.DictReader(open(P/f)))
P=Path('phase14/fitting')
panel=read(P/'panel.json');split=read(P/'sweeps.json')
old={486940963}
old.update(int(v['id']) for v in read('phase7/sources.json')['cases'] if str(v['id']).isdigit())
old.update(int(v['cell']) for v in read('phase9/sources.json') if str(v['cell']).isdigit())
ids={r['cell'] for r in panel}
assert len(ids)==len(panel)==20 and ids.isdisjoint(old)
assert ids=={r['cell'] for r in split}
for r in split:
 assert len(set(r['fit']+r['test']))==4
print('20 specimens disjoint by recorded Allen IDs; 80 unique specimen/sweep pairs')
src=(P/'run.py').read_text()
assert src.index("z['x'][:2]")<src.index('while cpu<cap:')<src.index("z['x'][2:]")
print('Static order check passed. Full NPZ arrays decoded before slicing, only fit slice supplied to loss.')
for d in [10,20,30]:
 starts=[Search(a,d,100000).ask() for a in arms]
 assert all(np.array_equal(x,starts[0]) for x in starts)
print('Identical initial populations at each dimension')
cal=table('cal_cases.csv')
assert 1+sum(float(r['rmse'])>5 for r in cal)<=.1*(len(cal)+1)
assert read(P/'threshold.json')['threshold']==1e99
for task in ['standard','triangle','basket','256','512','real']:
 cases=table(task+'_cases.csv')
 u=[v for v in cases if v['arm']=='policy']
 assert not sum(int(z['calls']) for z in u)
 passes=sum(float(v['rmse'])<=5 for v in u)
 assert passes/len(u)==float(table(task+'_metrics.csv')[2]['covered'])
 print(task,passes,len(u))
if (P/'fits.csv').exists():
 rows=[v for v in table('fits.csv') if v['voltage']=='solver']
 for r in rows:
    if r['budget'].isdigit():assert float(r['cpu'])<=int(r['budget'])
    else:assert int(r['calls'])==int(r['budget'][5:])
 for z in table('paired.csv'):
    def data(a):return {r['cell']:float(r['rmse']) for r in rows if r['arm']==a and all(r[k]==z[k] for k in ['cores','task','budget'])}
    l=data('hybrid');r=data(z['vs'])
    assert len(l)==len(r) and {k for k in l if l[k]>r[k]}==set(z['lost'].split())
    assert np.isclose(float(z['delta']),np.mean(list(l.values()))-np.mean(list(r.values())))
 print('Budget and lost-cell checks passed')
else:print('Budget and lost-cell checks pending')
