"""Inventory observed checkpoint times without editing any fit records."""
import csv
from pathlib import Path
import numpy as np

BUDGETS = (60, 300, 900, 3600)
ROOT = Path('phase14/cache/fit/jobs')

def inspect(z):
    times = {}
    previous = 0.
    for b in BUDGETS:
        raw = z[f'{b}_cpu']
        if raw.shape != () or raw.dtype.kind not in 'fiu':
            raise ValueError(f'invalid CPU scalar at {b}')
        val = float(raw)
        if not np.isfinite(val) or val <= previous:
            raise ValueError(f'invalid CPU sequence at {b}: {val}')
        times[b] = val
        previous = val
    return times

def audit(output=Path('phase14/fitting/budget_deviations.csv')):
    files = sorted(ROOT.glob('*.npz'))
    rows = []
    for f in files:
        n,t,i,a = f.stem.split('-')
        with np.load(f, allow_pickle=False) as z:
            times = inspect(z)
        for b,v in times.items():
            if v <= b:
                continue
            primary = n=='1' and a in ('hybrid','cma') and (t,b) in [('20',300),('real',900)]
            rows.append(dict(file=f.name,budget_s=b,observed_s=v,late_s=v-b,
                             primary=primary,review=primary or v-b>0.010))
    tmp = output.with_suffix('.tmp')
    with tmp.open('w') as stream:
        w = csv.DictWriter(stream,fieldnames='file budget_s observed_s late_s primary review'.split(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(output)
    print(len(files),'files',len(rows),'late checkpoints',len({r['file'] for r in rows}),
          'affected files',sum(r['primary'] for r in rows),'late primary snapshots')
    if any(r['review'] for r in rows):
        print('Manual review needed before reporting')
    return rows

if __name__=='__main__':
    audit()


def deviations(rows, cores, task, budget, arms):
    """Conservative cohort flag, including any subgroup of the cohort."""
    relevant = []
    for row in rows:
        n,t,_,a = Path(row['file']).stem.split('-')
        if n==str(cores) and t==task and a in arms and (
                budget=='first_snapshot' or str(row['budget_s'])==str(budget)):
            relevant.append(row['late_s'])
    return dict(late_snapshots=len(relevant),max_late_s=max(relevant,default=0.),
                timing_status='nominal only' if relevant else (
                    'call budget' if str(budget).startswith('calls') else 'within budget'))
