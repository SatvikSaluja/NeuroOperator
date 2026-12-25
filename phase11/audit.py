import csv,json,hashlib,datetime,h5py,numpy as np,sys
from pathlib import Path
sys.path.append('phase10')
from horizon_sim import guard
P=Path('phase10');C=Path('phase11/cache')
for r in json.load(open(P/'fetch_manifest.json')):
 guard()
 if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime(2026,12,31,20,tzinfo=datetime.timezone.utc):sys.exit('cutoff')
 assert r['split'] in ('train','validation')
 a=r['asset_id'];file=P/'cache/human'/f'{a}.nwb';out=C/f'audit-{a}.json'
 if out.exists():continue
 assert hashlib.sha256(file.read_bytes()).hexdigest()==r['sha256']
 with open('phase11/access.jsonl','a') as f:f.write(json.dumps(dict(**r,purpose='unit and clock audit',utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
 rows=[]
 with h5py.File(file,'r') as h:
  sweeps={int(z.attrs['sweep_number']):z for z in h['acquisition'].values()}
  cache=P/'cache'/f'human-{a}.npz'
  valid={}
  if cache.exists():
   with np.load(cache) as d:valid=dict(zip(d['sweep'],zip(d['x'],d['y'])))
  for u in h['stimulus/presentation'].values():
   i=int(u.attrs['sweep_number'])
   if i not in sweeps:continue
   v=sweeps[i];row=dict(asset=a,split=r['split'],sweep=i,used=int(i in valid))
   for k,q in [('i',u),('v',v)]:
    attr=q['data'].attrs
    row[k+'unit']=str(attr.get('unit'))
    row[k+'scale']=float(attr.get('conversion',1))
    row[k+'offset']=float(attr.get('offset',0))
    row[k+'rate']=float(q['starting_time'].attrs['rate'])
    row[k+'start']=np.asarray(q['starting_time'][()]).item()
   row['aligned']=int(abs(row['istart']-row['vstart'])<1e-8)
   row['replay']=''
   if i in valid:
    x,y=valid[i];current=u['data'][:].astype(float);response=v['data'][:]
    first=np.where(abs(current-current[0])>1)[0][0]
    ids=first-1+np.rint((np.arange(128)-15)*row['irate']/2000).astype(int)
    row['replay']=int(np.allclose(x,current[ids]*.001) and np.allclose(y,response[ids]))
   rows.append(row)
 out.with_suffix('.tmp').write_text(json.dumps(rows));out.with_suffix('.tmp').replace(out)
rows=[row for p in sorted(C.glob('audit-*.json')) for row in json.loads(p.read_text())]
with open('phase11/units.csv','w') as f:
 w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
