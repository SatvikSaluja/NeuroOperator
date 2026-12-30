"""Replay shared source profiles. Action draws are independent of the stimulus stream."""
from dad import Policy
from external import mu
from library import P,C,guard
from intervals import ci
from metrics import write
import torch as t
import numpy as np

@t.no_grad()
def replay(mode,seed):
    guard()
    net=Policy(mode)
    net.load_state_dict(t.load(C/f'dad-{seed}-{mode}.pt',map_location='cpu',weights_only=True))
    scenario=t.Generator().manual_seed(16642)
    action=t.Generator().manual_seed(seed)
    scores=[];norms=[]
    for i in range(32):
        theta=t.randn(64,512,2,2,generator=scenario)
        eps=t.randn(64,8,generator=scenario)
        h=t.zeros(64,16);score=0
        for j in range(8):
            if mode=='dad':x=net.dec(h)
            elif mode=='static':x=net.static[j].expand(64,-1)
            else:x=t.randn(64,2,generator=action)
            norms.append(x.norm(dim=1))
            loc=mu(theta,x)
            y=loc[:,0]+.5*eps[:,j]
            score=score-2*(y[:,None]-loc).square()
            h=h+net.enc(t.cat([x,y[:,None]],1))
        scores.append(np.log(512)+score[:,0]-t.logsumexp(score,1))
    score=t.cat(scores).numpy()
    if mode!='random':
        np.testing.assert_allclose(score,np.load(C/f'dad-{seed}-{mode}.npz')['score'],atol=2e-5,rtol=0)
    return score,t.cat(norms).numpy()

if __name__=='__main__':
    raw=[];scores={}
    for mode in ['dad','static','random']:
        results=[]
        for seed in [11,29,67]:
            s,r=replay(mode,seed);results.append(s)
            raw.append(dict(mode=mode,seed=seed,mean=s.mean(),mean_radius=r.mean(),max_radius=r.max()))
        scores[mode]=np.mean(results,axis=0)
    scores['jadai']=np.concatenate([np.load(C/f'jadai{i}.npz')['8'] for i in range(32)])
    write(P/'matched_reference.csv',raw)
    write(P/'reference_pairs.csv',[dict(method=k,reference='static',mean=x.mean(),**dict(zip(['diff','lo','hi'],ci(x-scores['static'])))) for k,x in scores.items() if k!='static'])
