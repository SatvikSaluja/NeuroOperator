from pathlib import Path
import datetime
C=Path('phase14/cache/fit')
print(datetime.datetime.now(datetime.timezone.utc))
print('training profiles',len(list(C.glob('train*.npz'))),'/ 1024')
if (C/'base.pt').exists():
 import torch
 print('baseline updates',torch.load(C/'base.pt',weights_only=False)[0],'/ 30000')
for n in [1,8]:
 for t in ['20','real','10','30']:
    print(n,t,len(list((C/'jobs').glob(f'{n}-{t}-*.npz'))),'/',120 if t=='real' else 192)
