from pathlib import Path
import csv,statistics,collections
P=Path('phase11')
def aggregate(name,keys):
 groups=collections.defaultdict(list)
 for r in csv.DictReader((P/f'{name}.csv').open()):
  if r.get('window','-1')!='-1':continue
  groups[tuple(r[k] for k in keys)].append(r)
 metrics=['rmse','relative','F1','F05']
 with (P/f'{name}_means.csv').open('w') as f:
  w=csv.writer(f,lineterminator='\n')
  w.writerow(keys+['runs','seeds']+metrics)
  for key,rows in sorted(groups.items()):
   means=[statistics.mean(float(r[k]) for r in rows) for k in metrics]
   w.writerow([*key,len(rows),len({r['seed'] for r in rows}),*means])
aggregate('learning',['arm','n','budget','step'])
aggregate('adaptation',['arm','n'])
