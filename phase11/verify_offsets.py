"""Independent raw-array check, separate from training and grid scorer."""
import csv,numpy as np
from pathlib import Path
P=Path('phase11');C=P/'cache'
def f1(v,y,tol):
 hits=total=0
 for a,b in zip(v,y):
  left,right=[list(np.where(np.diff(np.r_[False,t>=0].astype(int))==1)[0]) for t in (a,b)]
  total+=len(left)+len(right)
  for event in left:
   while right and right[0]<event-tol:right.pop(0)
   if right and right[0]<=event+tol:right.pop(0);hits+=1
 return 2*hits/total if total else np.nan
out=[]
for prefix,key,lo in [('','','64000'),('type1-','1-','65000'),('type0-','0-','65000')]:
 cases=[]
 for j in range(int(lo),int(lo)+64):
  with np.load(C/f'alias-{key}{j}.npz') as z:cases.append(z['y'])
 for r in csv.DictReader(open(P/f'{prefix}offset.csv')):
  if r['arm']=='solver':continue
  f=C/f"{prefix}offset-{r['family']}-{r['arm']}-{r['seed']}.npz"
  with np.load(f) as z:v=z['v'].astype(float)
  y=np.array(cases)[:,int(r['family']=='events')]
  def center(t):return t-t.mean(axis=1,keepdims=True)
  def norm(t):return np.linalg.norm(t,axis=1)
  vals=[np.mean(norm(v-y))/np.sqrt(128),np.mean(norm(center(v)-center(y))/norm(center(y))),f1(v,y,2),f1(v,y,1)]
  recorded=[float(r[k]) for k in ['rmse','relative','F1','F05']]
  np.testing.assert_allclose(vals,recorded,atol=1e-6,equal_nan=True)
  out.append([f.name,*vals])
with open(P/'recomputed.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['file','rmse','relative','F1','F05']);w.writerows(out)
print(len(out),'verified')
