from stats12 import *
from scipy.optimize import linear_sum_assignment
def count(a,b):
 def idx(v):return np.flatnonzero(np.diff(np.r_[0,(v>=0).astype(int)])==1)
 s,t=idx(a),idx(b);d=abs(s[:,None]-t)
 return [len(s)+len(t)]+[2*int((d[linear_sum_assignment(np.where(d<=k,d,1e6))]<=k).sum()) for k in [2,1]]
y=np.vstack([np.load(C/f'{t}-{i}.npz')['y'] for t in range(3) for i in range(870001,870129)])
rows=[]
for r in csv.DictReader((P/'final_seeds.csv').open()):
 n=r['model'].split('-')[1];s=r['seed']
 v=np.load(C/f'pred-{n}-{s}.npy')
 N=np.linalg.norm
 e=(v-y)
 a,b,c=np.sum([count(z,q) for z,q in zip(v,y)],0)
 res=[np.mean(N(e,axis=1)/np.sqrt(128)),np.mean(N(e-e.mean(1,keepdims=True),axis=1)/N(y-y.mean(1,keepdims=True),axis=1)),b/a,c/a]
 np.testing.assert_allclose(res,[float(r[k]) for k in keys],atol=1e-10,rtol=0)
 rows.append(dict(model=r['model'],seed=s,**dict(zip(keys,res))))
save('verified.csv',rows)
