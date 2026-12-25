import csv,hashlib,numpy as np
from pathlib import Path
base=Path('phase10/cache/grid')
groups={};seen=set()
prior={r['input_sha256'] for r in csv.DictReader(open('phase10/matched_manifest.csv'))}
for row in csv.DictReader(open('phase11/library.csv')):
 i,t=map(int,[row['profile'],row['type']])
 assert (i,t) not in seen
 seen.add((i,t))
 file=base/f'{t}-{i}.npz'
 assert hashlib.sha256(file.read_bytes()).hexdigest()==row['sha256']
 with np.load(file) as d:
  x,y,p=d['x'],d['y'],d['p']
 assert x.shape==(4,3,128) and y.shape==(4,1024)
 assert np.isfinite(y).all() and np.isfinite(x).all()
 np.testing.assert_array_equal(p,[float(row[k]) for k in ['ampa','gabaa','na','k']])
 key=hashlib.sha256(x.tobytes()+p.tobytes()).hexdigest()
 assert key not in prior
 assert groups.setdefault(i,key)==key
assert len(seen)==12288 and len(set(groups.values()))==4096
print('12288 unique cell/profile archives; 49152 finite trajectories; 4096 unique paired inputs; zero exact input duplicates against Phase 10 matched manifest.')
