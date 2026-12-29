from tables import *
import sys
sys.path.insert(0,'phase14/fitting')
from budget_audit import audit,deviations
late=audit()
rows=[]
for name in ('comparison.csv','fit-comparisons.csv','allen-comparisons.csv'):
    if (P/name).exists():
        values=list(csv.DictReader(open(P/name)))
        print(name,len(values))
        rows.extend(values)
keys=[tuple(r[k] for k in ('study','budget','metric','method','comparator')) for r in rows]
assert len(keys)==len(set(keys))
for row in rows:
    study=row['study']
    if study.startswith(('fit-','Allen-')):
        _,cores,task=study.split('-',2)
        if study.startswith('Allen-'):task='real'
        row.update(deviations(late,cores,task,row['budget'],[row['method'],row['comparator']]))
    else:
        row.update(late_snapshots='',max_late_s='',timing_status='separate protocol')
save('all-comparisons.csv',rows)
print('Total contrasts',len(rows),'primary',sum(r['classification']=='preregistered primary' for r in rows))
