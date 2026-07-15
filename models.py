import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def features(params,n=80):
    """Nominal Gaussian event envelopes, time and dimensionless gains."""
    a,b,p,d,_,double=torch.tensor(np.asarray(params),dtype=torch.float32).T[:,:,None]
    t=torch.arange(n)[None,:]*(80/n)
    return torch.stack(torch.broadcast_tensors(
        torch.exp(-.5*((t-p)/2.47)**2)+double*torch.exp(-.5*((t-p-8)/2.47)**2),
        torch.exp(-.5*((t-d)/3.85)**2),t/40-1,(a-1)/.4,(b-1)/.4),1)

def sensors(x):
    return torch.cat((x[:,:2,::x.size(-1)//80].flatten(1),x[:,3:,0]),1)

class Fourier(nn.Module):
    def __init__(self,w,m):
        super().__init__()
        self.local=nn.Conv1d(w,w,1)
        self.weight=nn.Parameter(torch.randn(m,w,w,2)/(2*w)**.5)

    def forward(self,x):
        m=len(self.weight)
        z=torch.fft.rfft(x)
        low=torch.bmm(z[:,:,:m].permute(2,0,1).contiguous(),
                      torch.view_as_complex(self.weight)).permute(1,2,0)
        return self.local(x)+torch.fft.irfft(F.pad(low,(0,z.size(-1)-m)),n=x.size(-1))

class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        name=name.removeprefix("fixed")
        self.name=name
        if name in ('mlp','deep'):
            self.branch=nn.Sequential(nn.Linear(162,96),nn.GELU(),nn.Linear(96,96),
                                      nn.GELU(),nn.Linear(96,160 if name=='mlp' else 64))
            if name=='deep':
                self.trunk=nn.Sequential(nn.Linear(17,64),nn.GELU(),nn.Linear(64,32))
            return
        w=12 if name=='small' else 20
        depth=2 if name=='small' else 3
        self.lift=nn.Conv1d(3 if name=='film' else 5,w,1)
        if name=='film':
            self.cond=nn.Linear(2,2*w)
        self.blocks=nn.ModuleList([nn.Conv1d(w,w,11,padding=5,dilation=1)
             if name=='cnn' else Fourier(w,4 if name=='low' else 16) for _ in range(depth)])
        self.read=nn.Conv1d(w,2,1)

    def forward(self,x):
        if self.name=='mlp':
            return self.branch(sensors(x)).reshape(-1,2,80)
        if self.name=='deep':
            t=x[0,2,:,None]
            phase=t*torch.pi*torch.arange(1,9)
            basis=self.trunk(torch.cat([t,phase.sin(),phase.cos()],1))
            return self.branch(sensors(x)).view(-1,2,32)@basis.T
        z=self.lift(x[:,:3] if self.name=='film' else x)
        if self.name=='film':
            a,b=self.cond(x[:,3:,0]).unsqueeze(-1).chunk(2,1)
        for layer in self.blocks:
            z=layer(z)
            if self.name=='film':
                z=z*(1+a)+b
            z=F.gelu(z)
        return self.read(z)
