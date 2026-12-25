"""Fill missing early snapshots after generation. Run before the main sweep resumes."""
from train import *
vx,b,_=data(42000,64,3)
for n in (2048,4096):
 guard()
 train=samples(n)
 for s in [11,29,67]:fit(s,'w60',n,300,7200,train,(vx,b[:,7::8]))
