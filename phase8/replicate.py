"""Frozen, matched replication. See REPLICATION.md."""
import sys
from pathlib import Path

N = 96
if sys.argv[2] == "simulate":
    from generate import Cell, check, np, run, save, solve, stimulus
    cell = Cell(0, "L5")
    for i in range(N):
        check()
        if Path("phase8/STOP").exists():
            sys.exit(75)
        path = run / f"replica{i}.npz"
        if path.exists():
            continue
        inputs = [stimulus("test", 8100000 + 4*i + j, 0) for j in range(4)]
        x = np.stack([a[0] for a in inputs])
        p = inputs[0][1]
        y = np.stack([solve([cell], u[None], p[None])[0][0] for u in x])
        save(path, lambda f: np.savez_compressed(f, x=x, p=p, y=y))
    sys.exit()

from cell import load, forward
from shared import check, features, np, score, seeds, stack, torch, write

check()
d = stack("replica", N)
y = np.vstack(d["y"])
assert np.unique(d["p"], axis=0).shape[0] == N
x = features(np.vstack(d["x"]), d["p"].repeat(4, 0))
center = lambda a: a - a.mean(-1, keepdims=True)
norm = lambda a: np.linalg.norm(a, axis=-1)
den = norm(center(y))
assert (den > 1e-10).all()
rows, pairs, errors = [], [], {}
with torch.no_grad():
    for trained in ("short", "reset_scratch"):
        for seed in seeds:
            check()
            model = load(trained, seed).eval()
            for policy in ("short", "reset_scratch"):
                key = trained + "/" + policy
                v = forward(model, policy, (x, None, None, None))[0].numpy()*30-65
                diff = v-y
                errors.setdefault(key, []).append(np.stack([
                    norm(diff)/np.sqrt(y.shape[-1]), norm(center(diff))/den
                ]).reshape(2,N,4).mean(-1))
                for k, drive in enumerate(("step","ramp","noise","synaptic","all")):
                    sl = slice(k,None,4) if k<4 else slice(None)
                    rows.append(dict(arm=key, seed=seed, drive=drive, **score(v[sl],y[sl])))
write("replica_scores",rows)
draws = np.random.default_rng(812).integers(N,size=(10000,N))
a,b,c,e = ("short/short","short/reset_scratch","reset_scratch/short","reset_scratch/reset_scratch")
for arm,control in [(a,e),(a,b),(c,e)]:
    delta = np.mean(errors[arm],0)-np.mean(errors[control],0)
    for metric, values in zip(("mV","relative"),delta):
        low,high = np.quantile(values[draws].mean(1),[.05/12,1-.05/12])
        pairs.append(dict(arm=arm,control=control,metric=metric,delta=values.mean(),low=low,high=high))
write("replica_pairs",pairs)
