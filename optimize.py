"""Multi-start projected Adam through full FNO and new NEURON replays."""
import sys

if __name__=='__main__' and sys.argv[1]=='solve':
    from train import *
    models=[restore('fno',s)[:2] for s in seeds]
    for model,_ in models:
        model.requires_grad_(False)
    truth=np.array([np.load(f'data/off0_{i}.npz')['params'] for i in range(32)])
    clean=np.array([np.load(f'data/off0_{i}.npz')['y'][:,:320:4].sum(0) for i in range(32)])
    obs=clean[:,20:76:4]+np.random.default_rng(919).normal(0,.001,(32,14))
    t=time.perf_counter()
    theta=torch.tensor([[.7,.7],[1.,1.],[1.3,1.3]],requires_grad=False).repeat_interleave(32,0).requires_grad_()
    opt=torch.optim.Adam([theta],lr=.025)
    x=features(truth).repeat(3,1,1)
    best=torch.full((96,),float('inf'))
    bestx=theta.detach().clone()
    for _ in range(100):
        opt.zero_grad()
        z=torch.cat([x[:,:3],((theta[:,:,None]-1)/.4).expand(-1,-1,80)],1)
        q=sum(m(z)*s for m,s in models).sum(1)[:,20:76:4]/3
        loss=((q-torch.tensor(obs).repeat(3,1))/.001).square().mean(1)
        loss.sum().backward()
        assert torch.isfinite(theta.grad).all()
        with torch.no_grad():
            mask=loss<best
            bestx[mask]=theta[mask]
            best[mask]=loss[mask].float()
            opt.step()
            theta.clamp_(.65,1.35)
    idx=best.view(3,32).argmin(0)*32+torch.arange(32)
    est=bestx[idx].numpy()
    print('seconds, MAE, MAE by start',time.perf_counter()-t,abs(est-truth[:,:2]).mean(),
          abs(bestx.numpy().reshape(3,32,2)-truth[None,:,:2]).mean((1,2)))
    np.savez(O/'adam.npz',theta=est,starts=bestx.numpy(),loss=best.numpy(),obs=obs,true=truth,clean=clean)
elif __name__=='__main__':
    from generate import *
    f=np.load('out/adam.npz')
    rows=[('replay',i,float(a),float(b),26.,52.,99999,0) for i,(a,b) in enumerate(f['theta'])]
    Path('data/replay.json').write_text(json.dumps(rows))
    with mp.get_context('spawn').Pool(4) as pool:
        print('simulation seconds',sum(pool.map(run,rows)))
    y=np.stack([np.load(f'data/replay_{i}.npz')['y'][:,:320:4].sum(0) for i in range(32)])
    print('relative replay error',np.mean(np.linalg.norm(y-f['clean'],axis=1)/np.linalg.norm(f['clean'],axis=1)))
