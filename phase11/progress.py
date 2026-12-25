from pathlib import Path
import csv,collections,json
c=Path('phase11/cache')
lib=Path('phase10/cache/grid')
counts={}
for t in range(3):counts[t]=sum(1 for p in lib.glob(f'{t}-5*.npz') if 51000<=int(p.stem.split('-')[1])<55096)
print('Training profiles by type',counts,'trajectories',4*sum(counts.values()))
print('Human completed',len(list(c.glob('human*.csv'))),'skipped',len(list(c.glob('human*.skip'))))
runs=collections.Counter()
for path in c.glob('*.csv'):
 if path.name.startswith('human'):continue
 for row in csv.DictReader(path.open()):
  if row['window']=='-1':runs['horizon' if row['arm'].startswith('h') else 'scaling',row['step']]+=1
print('Completed snapshots',dict(runs))
