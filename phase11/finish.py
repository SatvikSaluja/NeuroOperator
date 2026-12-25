from train import *
from report import summary
guard()
x,y=samples(512);vx,b,_=data(42000,64,3);b=b[:,7::8]
pred=[]
for s in [11,29,67]:
 ck=torch.load(C/f'w60-{s}-512-7200.pt',weights_only=False)
 assert ck[0]==7200
 m=Net('w60');m.load_state_dict(ck[1]);pred.append(predict(m,vx).numpy()*30-65)
 for end in [300,1800,7200]:fit(s,'distill',512,end,7200,(x,y),(vx,b))
rows=[]
for name,v in zip(['11','29','67','ensemble'],pred+[np.mean(pred,0)]):
 rm,rel,f1,half=score(v,b.numpy(),2)
 rows.append(dict(model=name,rmse=rm,relative=rel,F1=f1,F05=half))
save(Path('phase11/ensemble.csv'),rows)
summary()
