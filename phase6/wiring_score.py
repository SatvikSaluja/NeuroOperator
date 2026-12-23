"""Zero-shot directed graph inference. Only predicted crossings drive online updates."""

from base import D, T, cfg, guard, kernel, load, np, root, run, save, sys
from feedback2 import integrate
from train2 import features, model, torch

from evaluate import crossings, forecast

names = ["ring", "rewired", "sparse", "full"]


def delivered(x, y, m):
    r = x.copy()
    s = crossings(y)[:, :, :-D].astype(float)
    for j in range(2):
        r[:, :, j + 1, D:] += np.einsum("bst,bsd->bdt", s[:, j::2], m[:, j::2])
    return r


def openloop(ms, x, p):
    out = np.empty((len(x), 16, T))
    for j, m in enumerate(ms):
        out[:, j::2] = forecast(
            m, x[:, j::2].reshape(-1, 3, T), p[:, j::2].reshape(-1, 4)
        ).reshape(-1, 8, T)
    return out


def online(ms, x, p, m):
    b = len(x)
    z = features(x.reshape(-1, 3, T), p.reshape(-1, 4), dtype=torch.float64).reshape(
        b, 16, 8, T
    )
    impulse = kernel(np.eye(1, T)[0])
    state = [None, None]
    v = np.empty((b, 16, T))
    for t in range(0, T, D):
        for j, net in enumerate(ms):
            q = z[:, j::2, :, t : t + D].reshape(-1, 8, D)
            h, state[j] = net.blocks(net.lift(q).transpose(1, 2), state[j])
            v[:, j::2, t : t + D] = (
                (30 * net.read(h.transpose(1, 2)) - 65).reshape(b, 8, D).numpy()
            )
        if t + D == T:
            break
        s = crossings(v[:, :, max(0, t - 1) : t + D])[:, :, -D:]
        for u, src, k in zip(*np.where(s)):
            start = t + D + k
            weights = m[u, src] * 50 * p[u, :, src % 2]
            z[u, :, 1 + src % 2, start:] += torch.from_numpy(
                weights[:, None] * impulse[: T - start]
            )
    replay = openloop(ms, delivered(x, v, m), p)
    np.testing.assert_array_equal(crossings(replay), crossings(v))
    np.testing.assert_allclose(replay, v, atol=1e-6, rtol=0)
    return v


@torch.no_grad()
def predict(k):
    d = load("pair")
    x, p = d["x"], d["p"]
    for seed in cfg["seeds"]:
        ms = [model(j, "original", seed).double() for j in range(2)]
        for j, net in enumerate(ms):
            f = (
                root
                / ("long-v1" if k == 2304 else "long-v2")
                / f"models/{j}-{seed}-{k}.pt"
            )
            net.load_state_dict(torch.load(f, weights_only=True)["weights"])
        for name in names + ["wrong", "ignore"]:
            guard()
            f = run / f"models/{k}-{seed}-{name}.npz"
            if f.exists():
                continue
            pred = []
            diag = []
            for i in range(0, len(x), 32):
                sl = slice(i, i + 32)
                a, q = x[sl], p[sl]
                if name == "ignore":
                    pred.append(openloop(ms, a, q))
                    continue
                edges = d[name + "_edges"][sl]
                v = online(ms, a, q, edges)
                if name == "ring" and i == 0:
                    old = integrate(ms, a, q)
                    np.testing.assert_allclose(v, old, atol=1e-6, rtol=0)
                pred.append(v)
                if name in names:
                    diag.append(openloop(ms, delivered(a, d[name][sl], edges), q))
            save(
                f,
                lambda w: np.savez_compressed(
                    w,
                    pred=np.concatenate(pred),
                    forced=np.concatenate(diag) if diag else [],
                ),
            )
            print(k, seed, name, flush=True)


if __name__ == "__main__":
    predict(int(sys.argv[2]))
