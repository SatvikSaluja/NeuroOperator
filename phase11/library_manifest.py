import hashlib,numpy as np,csv
from pathlib import Path
rows=[]
for i in range(51000,55096):
 p=np.random.default_rng(i).uniform(.85,1.15,4)
 for t in range(3):
  f=Path(f'phase10/cache/grid/{t}-{i}.npz')
  if not f.exists():continue
  rows.append([i,t,4,*p,hashlib.sha256(f.read_bytes()).hexdigest()])
with open('phase11/library.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['profile','type','trajectories','ampa','gabaa','na','k','sha256']);w.writerows(rows)
print(len(rows)*4,'of 49152')
