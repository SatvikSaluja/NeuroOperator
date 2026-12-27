import sys,json,hashlib,subprocess,h5py,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'phase9')
from windows9 import window
P=Path('phase14/fitting');C=Path('phase14/cache/fit')
def one(r):
 i=r['cell']; f=C/f'{i}.nwb'; manifest=C/f'{i}.json'
 if manifest.exists():return json.load(open(manifest))
 url='https://api.brain-map.org/api/v2/well_known_file_download/'+str(r['file'])
 if not f.exists():
    subprocess.run(['curl','-fsSL','--retry','2','--max-time','240',url,'-o',str(f)+'.tmp'],check=True)
    Path(str(f)+'.tmp').replace(f)
 rows=[];fail=[]
 with h5py.File(f) as z:
    for k,u in z['stimulus/presentation'].items():
        if u['aibs_stimulus_name'][()].decode()!='Long Square':continue
        try:x,y,a,*_=window(u,z['acquisition/timeseries'][k],'Long Square',False)
        except ValueError as e:fail.append([k,str(e)]);continue
        if 20<=a<=1400:rows.append((k,x,y))
 rows.sort(key=lambda v:hashlib.sha256(f'{i}:{v[0]}'.encode()).digest())
 fit=[q[0] for q in rows[:2]];test=[q[0] for q in rows[2:4]]
 assert not set(fit)&set(test)
 np.savez(C/f'{i}.npz',x=[u[1] for u in rows[:4]],y=[u[2] for u in rows[:4]])
 rec=dict(cell=i,url=url,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),fit=fit,test=test,failed=fail,eligible=len(rows)>=3)
 manifest.write_text(json.dumps(rec))
 return rec
with ThreadPoolExecutor(3) as pool:out=list(pool.map(one,json.load(open(P/'panel.json'))))
json.dump(out,open(P/'sweeps.json','w'),indent=2)
