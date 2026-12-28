"""Read only completed Allen fits. No new access to raw archives."""
from tables import *
import efel
assert efel.__version__=='5.7.34'
F=Path('phase14/fitting')
cache=Path('phase14/cache/fit')
panel={r['cell']:r for r in json.load(open(F/'panel.json'))}
sweeps={r['cell']:r for r in json.load(open(F/'sweeps.json')) if r['eligible']}
assert len(panel)==len(sweeps)==20 and panel.keys()==sweeps.keys()
arms=['hybrid','cma','abc','bo','grad','evo']
features=['Spikecount','time_to_first_spike','AP_amplitude']
def extract(y):
    traces=[dict(T=(np.arange(128)+1)*.5,V=v.astype(float),stim_start=[8.],stim_end=[64.]) for v in y]
    values=efel.get_feature_values(traces,features,raise_warnings=False)
    return np.array([[np.mean(v[k]) if v[k] is not None and len(v[k]) else np.nan for k in features] for v in values])

def cases():
    rows=[]
    for i,rule in sweeps.items():
        assert len(rule['fit'])==len(rule['test'])==2 and not set(rule['fit'])&set(rule['test'])
        with np.load(cache/f'{i}.npz') as z:y=z['y'][2:]
        target=extract(y)
        for n in [1,8]:
            for a in arms:
                f=cache/'jobs'/f'{n}-real-{i}-{a}.npz'
                if not f.exists():continue
                with np.load(f) as z:
                    np.testing.assert_array_equal(z['y'],y)
                    v=z['3600'];fit=float(z['3600_fit'])
                bad=not np.isfinite(v).all()
                pred=np.full_like(target,np.nan) if bad else extract(v)
                for j,sweep in enumerate(rule['test']):
                    row=dict(cell=i,species=panel[i]['species'],cores=n,arm=a,sweep=sweep,fit=fit,
                             flag=int(bad or not np.isfinite(fit) or fit>8))
                    for col,key in enumerate(features):
                        row['true_'+key]=target[j,col]
                        row['est_'+key]=pred[j,col]
                        row[key]=abs(target[j,col]-pred[j,col])
                    row['rmse']=np.sqrt(np.mean((v[j]-y[j])**2))
                    row['relative']=np.std(v[j]-y[j])/np.std(y[j]) if np.std(y[j]) else np.nan
                    for tol,label in [(2,'F1'),(1,'F05')]:
                        def spikes(z):return list(np.flatnonzero((z>=0)&(np.r_[-65,z[:-1]]<0)))
                        p,q=spikes(v[j]),spikes(y[j])
                        den=len(p)+len(q); hits=0
                        while p and q:
                            if p[0]<q[0]-tol:p.pop(0)
                            elif q[0]<p[0]-tol:q.pop(0)
                            else:p.pop(0);q.pop(0);hits+=2
                        row[label]=hits/den if den else np.nan
                    rows.append(row)
    return rows

def main():
    rows=cases()
    print('Allen records validated',len(rows)//2,'of 240')
    if len(rows)!=480:return
    save('allen-traces.csv',rows)
    for n in (1,8):
        for species in ['pooled',*sorted({r['species'] for r in rows})]:
            g=defaultdict(list)
            for r in rows:
                if r['cores']==n and species in ('pooled',r['species']):g[r['arm'],r['cell']].append(r)
            ids=sorted(i for a,i in g if a=='hybrid')
            study=f'Allen-{n}-{species}'
            for arm in arms:
                for key in ['flag',*features,'rmse','relative','F1','F05']:
                    def values(a,i):return np.array([r[key] for r in g[a,i]])
                    def avg(arr):return np.mean(arr[np.isfinite(arr)]) if np.isfinite(arr).any() else np.nan
                    compare(study,3600,key,ids,'100000+cell',arm,[avg(values(arm,i)) for i in ids])
                    if arm=='hybrid':continue
                    for mode in (['all'] if key=='flag' else ['all','unflagged']):
                        selected=[i for i in ids if mode=='all' or not any(g[a,i][0]['flag'] for a in (arm,'hybrid'))]
                        def paired(a,i):
                            mask=np.isfinite(values(arm,i))&np.isfinite(values('hybrid',i))
                            return avg(values(a,i)[mask])
                        compare(study+'-'+mode,3600,key,selected,'100000+cell','hybrid',
                            [paired('hybrid',i) for i in selected],arm,[paired(arm,i) for i in selected])
    save('allen-comparisons.csv',pairs);save('allen-summary.csv',list({tuple(v.values()):v for v in summaries}.values()))
    print('Allen contrasts',len(pairs))
if __name__=='__main__':main()
