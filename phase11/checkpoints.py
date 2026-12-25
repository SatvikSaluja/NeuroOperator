"""Validate resume state without performing a training update."""
import csv,torch
from train import Net,Path,C
from cell import load
rows=[]
for path in sorted(C.glob('*.pt')):
 key=path.stem.split('-')
 data=torch.load(path,map_location='cpu',weights_only=False)
 step,w,opt=data[:3]
 if key[0]=='human':
  m=load('adapt',int(key[-1]),True);budget=300
 else:
  m=Net(key[0]);budget=int(key[-1])
 m.load_state_dict(w,strict=True)
 adam=torch.optim.Adam(m.parameters())
 adam.load_state_dict(opt)
 assert 0<step<=budget and step%100==0
 assert all(torch.isfinite(t).all() for t in w.values())
 assert all(torch.isfinite(t).all() for state in adam.state.values() for t in state.values() if torch.is_tensor(t))
 assert {int(state['step']) for state in adam.state.values()}=={step}
 rows.append([path.stem,step,budget])
with open('phase11/checkpoints.csv','w') as f:
 wr=csv.writer(f,lineterminator='\n');wr.writerow(['checkpoint','saved_update','budget']);wr.writerows(rows)
print(len(rows),'model and optimizer states loaded')
