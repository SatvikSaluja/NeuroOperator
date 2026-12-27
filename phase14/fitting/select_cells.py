import json,hashlib,re
from pathlib import Path
P=Path('phase14/fitting')
C=Path('phase14/cache/fit')
C.mkdir(exist_ok=True)
def load(p):return json.load(open(p))
def norm(x):return re.sub('[^a-z0-9]','',str(x).lower().removeprefix('sub-'))
r=sorted(load('phase6/stress-v1/data/allen.json')['msg'],key=lambda z:z['specimen__id'])
seen={'486940963'}
for z in load('phase7/sources.json')['cases']+load('phase9/sources.json')+load('phase9/temperature.json')+load('phase10/DANDI_DONORS.json')['records']:
 seen.update(norm(z.get(k,'')) for k in ['id','cell','donor'])
def ids(a):return {norm(a[k]) for k in ('donor__id','specimen__id','specimen__name','donor__name')} - {''}
for a in r:
 if ids(a)&seen:seen.update(ids(a))
prior=seen.copy()
out=[]
for species in ['Homo Sapiens','Mus musculus']:
 n=0
 for layers in [['5'],['2','3','2/3']]:
    for a in r:
        if n>=10:break
        if a['donor__species']!=species or a['structure__layer'] not in layers or not a['donor__id'] or not a['erwkf__id'] or a['tag__dendrite_type']!='spiny' or ids(a)&seen:continue
        out.append(dict(species=species,layer=a['structure__layer'],cell=a['specimen__id'],donor=a['donor__id'],file=a['erwkf__id'],overlap=sorted(ids(a)&prior)))
        seen.update(ids(a));n+=1
 print(species,n)
json.dump(out,open(P/'cells.json','w'),indent=2)
old={str(z.get('cell',z.get('id'))) for z in load('phase7/sources.json')['cases']+load('phase9/sources.json')}|{'486940963'}
block={norm(z['donor']) for z in load('phase10/DANDI_DONORS.json')['records']}
selected=set()
for layers in [['5'],['2','3','2/3']]:
 for a in r:
    if len(selected)>=10:break
    d=a['donor__id']
    if a['donor__species']!='Homo Sapiens' or a['structure__layer'] not in layers or not d or not a['erwkf__id'] or a['tag__dendrite_type']!='spiny' or d in selected or ids(a)&block or str(a['specimen__id']) in old:continue
    selected.add(d)
    out.append(dict(species='Homo Sapiens',layer=a['structure__layer'],cell=a['specimen__id'],donor=d,file=a['erwkf__id'],overlap=sorted(ids(a)&prior)))
assert len(out)==20 and not {str(q['cell']) for q in out}&old
json.dump(out,open(P/'panel.json','w'),indent=2)
