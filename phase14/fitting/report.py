from physical import *
import csv,json
from collections import defaultdict
def save(name,rows):
 if not rows:return
 with (P/name).open('w') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(v,y):
 e=v-y
 def spikes(a):return np.flatnonzero((a>=0)&(np.r_[-65,a[:-1]]<0))
 r=[np.sqrt((e**2).mean(1)).mean(),np.mean(e.std(1)/y.std(1))]
 for tol in [2,1]:
    hits=den=0
    for a,b in zip(v,y):
        u,z=spikes(a),spikes(b);den+=len(u)+len(z)
        j=0
        for t in u:
            while j<len(z) and z[j]<t-tol:j+=1
            if j<len(z) and z[j]<=t+tol:hits+=1;j+=1
    r.extend([2*hits,den])
 return r
def ci(a,primary=False):
 a=np.array(a);ix=np.random.default_rng(144).integers(len(a),size=(5000,len(a)))
 q=.00625 if primary else .025
 return np.quantile(a[ix].mean(1),[q,1-q])
def main():
 from budget_audit import audit,deviations
 late=audit()
 rows=[];pairs=[];costs=[];allgroups=defaultdict(dict)
 for f in sorted((C/'jobs').glob('*.npz')):
    n,t,i,a=f.stem.split('-')
    with np.load(f) as z:
        for k in ['60','300','900','3600','calls128','calls256']:
            if k not in z:continue
            truth=z['truth'];low=z[k+'_low'];high=z[k+'_high']
            for kind in ['','net']:
                if kind+k not in z:continue
                m=metrics(z[kind+k],z['y'])
                row=dict(cores=n,task=t,cell=i,arm=a,budget=k,voltage=kind or 'solver',rmse=m[0],relative=m[1],
                    F1=m[2]/m[3] if m[3] else np.nan,F05=m[4]/m[5] if m[5] else np.nan,
                    param_mae=np.abs(z[k+'_estimate']-truth).mean()*.3,width=(high-low).mean()*.3,
                    truth_inside=np.mean((low<=truth)&(truth<=high)) if t!='real' else np.nan,
                    **{v:z[k+'_'+v].item() for v in ['cpu','wall','calls','n','fit','hit']})
                row['late_s']=max(0.,row['cpu']-int(k)) if k.isdigit() else None
                rows.append(row)
                if not kind:allgroups[n,t,k,a][i]=row
 for (n,t,k,a),r in list(allgroups.items()):
    if a!='hybrid':continue
    for b in ['cma','bo','grad','evo','abc']:
        z=allgroups[n,t,k,b]
        if len(r)!=len(z) or len(r)!=(20 if t=='real' else 32) or r.keys()!=z.keys():continue
        p=n=='1' and (t,k,b) in [('20','300','cma'),('real','900','cma'),('20','calls256','abc')]
        d=[r[i]['rmse']-z[i]['rmse'] for i in r]
        lo,hi=ci(d,p)
        pairs.append(dict(cores=n,task=t,budget=k,vs=b,primary=p,**deviations(late,n,t,k,[a,b]),delta=np.mean(d),low=lo,high=hi,lost=' '.join(i for i,v in zip(r,d) if v>0)))
        if k=='3600':
            def crossing(arm,i):
                return next((u for u in [60,300,900,3600] if allgroups[n,t,str(u),arm][i]['rmse']<=(8 if t=='real' else 2)),None)
            times=[(crossing(b,i),crossing(a,i)) for i in r]
            both=[u/v for u,v in times if u and v]
            ratio,lower,upper=(np.mean(both),*ci(both)) if both else [np.nan]*3
            costs.append(dict(cores=n,task=t,vs=b,**deviations(late,n,t,'first_snapshot',[a,b]),both=len(both),baseline=sum(bool(u) for u,v in times),hybrid=sum(bool(v) for u,v in times),ratio=ratio,low=lower,high=upper))
 save('fits.csv',rows);save('paired.csv',pairs);save('time.csv',costs)
if __name__=='__main__':main()
