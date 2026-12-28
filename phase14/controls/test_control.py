"""Deterministic fake clock and mock forward map; no experimental data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import json
class Clock:
    t=0
    def perf_counter(self):return self.t
    def process_time(self):return self.t*.8
time=Clock()
class Engine:
    def run(self,a,k='0.025'):
        time.t+=.1
        return np.asarray(a)
eng=Engine()
bounds=(.75,1.25)
matched='0.03125'
budgets=[10,40]
def write(path,z):path.write_text(json.dumps(z))
def guard():pass
def score(v,y):return {'rmse':float(np.mean((v-y)**2)**.5)}
text=Path('phase14/controls/timed.py').read_text()
exec(text[text.index('def optimize'):text.index('for k in seeds+')])
with TemporaryDirectory() as tmp:
    a=np.array([1.12,.81])
    for arm in ('solver','matched','random','hybrid','coarse_init','random_init','gru'):
        file=Path(tmp)/arm
        state=optimize(arm,1,11,a,file)
        assert state==optimize(arm,1,11,a,file)
        rows=replay(state,1,11,arm,a,a)['rows']
        assert [r['budget'] for r in rows]==budgets
        assert all(r['wall']<=r['budget'] and r['cpu']<=r['wall'] for r in rows)
        if arm in ('hybrid','coarse_init'):assert len(rows[0]['calls'])==2
        if arm=='matched':assert list(rows[0]['calls'])==[matched]
print('7 mock arms passed')
