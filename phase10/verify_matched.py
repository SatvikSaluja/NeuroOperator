"""Audit inputs and split integrity without loading endpoint voltages."""
from pathlib import Path
import hashlib,csv,numpy as np
C=Path('phase10/cache/grid')
def digest(v):return hashlib.sha256(v).hexdigest()
seen=set()
rows=[]
for name,base,n in [('train',41000,512),('validation',42000,64),('test',43000,128)]:
 for j in range(base,base+n):
  hashes=[]
  for t in range(3):
   file=C/f'{t}-{j}.npz'
   with np.load(file) as d:
    x,p=d['x'],d['p']
    assert 'y' in d.files and x.shape==(4,3,128) and p.shape==(4,)
    assert np.isfinite(x).all() and np.all((p>=.85)&(p<=1.15))
    hashes.append(digest(x.tobytes()+p.tobytes()))
   rows.append((name,j,t,hashes[-1],digest(file.read_bytes())))
  assert len(set(hashes))==1 and hashes[0] not in seen
  seen.add(hashes[0])
with open('phase10/matched_manifest.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['split','profile','type','input_sha256','archive_sha256']);w.writerows(rows)
print(len(seen),'distinct profile inputs;',len(rows)*4,'trajectories')
