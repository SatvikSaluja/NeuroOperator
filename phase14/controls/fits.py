"""Analyze whole methods only. Keep each CPU/calls budget and comparator separate."""
from tables import *
import sys
sys.path.insert(0,'phase14/fitting')
from report import metrics
D=Path('phase14/cache/fit/jobs')
def data(n,t,a):
    fs=sorted(D.glob(f'{n}-{t}-*-{a}.npz'))
    if len(fs)!=(20 if t=='real' else 32):return {}
    result={}
    for f in fs:
        with np.load(f) as z:
            rows={}
            for k in ['60','300','900','3600','calls128','calls256']:
                if k not in z:continue
                r,l,h,d,g,_=metrics(z[k],z['y'])
                rows[k]=dict(rmse=r,relative=l,F1=h/d if d else np.nan,F05=g/d if d else np.nan)
                if t!='real':rows[k]['mae']=np.abs(z[k+'_estimate']-z['truth']).mean()*.3
            effs={}
            for metric,cut in [('rmse',8 if t=='real' else 2),('mae',.01)]:
                if t=='real' and metric=='mae':continue
                hits=[b for b in (60,300,900,3600) if rows[str(b)][metric]<=cut]
                effs['time_'+metric]=min(hits,default=3600)
                effs['hit_'+metric]=int(bool(hits))
            rows['first_snapshot']=effs
            result[f.stem.split('-')[2]]=rows
    return result

def main():
    for n in (1,8):
        for t in ['20','real','10','30']:
            study=f'fit-{n}-{t}'
            groups={a:data(n,t,a) for a in ['hybrid','abc','cma','bo','evo','grad']}
            for a,group in groups.items():
                if not group:continue
                ids=sorted(group)
                for k in group[ids[0]]:
                    for metric in group[ids[0]][k]:
                        def vec(arm):return [groups[arm][i][k][metric] for i in ids]
                        compare(study,k,metric,ids,'100000+cell',a,vec(a))
                        if a=='hybrid' or not groups['hybrid']:continue
                        assert group.keys()==groups['hybrid'].keys()
                        if k.startswith('calls') and a!='abc':continue
                        primary=n==1 and metric=='rmse' and (t,k,a) in [('20','300','cma'),('real','900','cma'),('20','calls256','abc')]
                        compare(study,k,metric,ids,'100000+cell','hybrid',vec('hybrid'),a,vec(a),primary)
    save('fit-comparisons.csv',pairs);save('fit-summary.csv',summaries)
    print('completed-arm contrasts',len(pairs))
if __name__=='__main__':main()
