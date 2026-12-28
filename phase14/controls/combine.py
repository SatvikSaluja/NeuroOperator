from tables import *
rows=[]
for name in ('comparison.csv','fit-comparisons.csv','allen-comparisons.csv'):
    if (P/name).exists():
        values=list(csv.DictReader(open(P/name)))
        print(name,len(values))
        rows.extend(values)
keys=[tuple(r[k] for k in ('study','budget','metric','method','comparator')) for r in rows]
assert len(keys)==len(set(keys))
save('all-comparisons.csv',rows)
print('Total contrasts',len(rows),'primary',sum(r['classification']=='preregistered primary' for r in rows))
