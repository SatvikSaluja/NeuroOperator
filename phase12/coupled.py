from stats12 import *
import sys, os

sys.path.insert(0, "phase11")
from train import Net, torch, guard, features_long, F


full = os.getenv("FULL_CIRCUIT") == "1"
out = C / "full" if full else C
if full:
    import stats12
    stats12.P = P / "full"
    out.mkdir(exist_ok=True)

def stack(files):
    rows = []
    for f in files:
        with np.load(f) as z:
            rows.append(dict(z))
    return {k: np.stack([r[k] for r in rows if k in r]) for k in rows[0]}


def inp(x, p, tag, l):
    f = features_long(x, p, l)
    return torch.cat(
        [
            f,
            F.one_hot(torch.tensor(tag), 4)
            .float()[:, :, None]
            .expand(-1, -1, x.shape[-1]),
        ],
        1,
    )


def fit(s, l):
    d = stack(sorted(C.glob("adapt-*.npz")))
    assert len(d["x"]) == 128
    x = inp(np.vstack(d["x"])[:, :, :l], d["p"].repeat(4, 0), np.arange(512) // 256, l)
    y = torch.FloatTensor((np.vstack(d["y"])[:, :l] + 65) / 30)
    torch.manual_seed(s)
    m = Net("w60")
    budget = 30000 if full else 300
    if not full:
        m.load_state_dict(
            torch.load(f"phase11/cache/w60-{s}-512-30000.pt", weights_only=False)[1]
        )
    opt = torch.optim.Adam(m.parameters())
    ck = out / f"net-{l}-{s}.pt"
    start = 0
    if ck.exists():
        start, w, o = torch.load(ck, weights_only=False)
        m.load_state_dict(w)
        opt.load_state_dict(o)
    for j in range(start, budget):
        if j % 10 == 0:
            guard()
        ix = np.random.default_rng([s, j]).integers(len(x), size=16)
        opt.param_groups[0]["lr"] = float(
            (10 if full else 1) * (0.00001 + 0.000095 * (1 + np.cos(np.pi * j / (budget - 1))))
        )
        loss = F.mse_loss(m(x[ix]), y[ix])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if (j + 1) % 100 == 0:
            torch.save(
                (j + 1, m.state_dict(), opt.state_dict()), ck.with_suffix(".tmp")
            )
            ck.with_suffix(".tmp").replace(ck)
            if full:
                import time
                print(time.time(), s, l, j+1, loss.item(), flush=True)
    return m.eval()


@torch.no_grad()
def rollout(m, x, p, adj, l):
    n, _, _, T = x.shape
    a = torch.FloatTensor(adj)
    f = inp(x.reshape(-1, 3, T), p.reshape(-1, 4), np.arange(16 * n) % 2, l).reshape(
        n, 16, 12, T
    )
    v = torch.full((n, 16, T), -65.0)
    state = None
    z = np.zeros((4, 3, T))
    z[:, 1, :4] = np.eye(4)
    impulses = features_long(z, np.ones((4, 4)), T)[:, 1]
    gains = torch.FloatTensor(p[:, :, :2])
    for t in range(0, T, 4):
        u = m.embed(f[:, :, :, t : t + 4].reshape(-1, 12, 4))
        out, state = m.state(u.transpose(1, 2), state)
        now = m.head(out).reshape(n, 16, 4) * 30 - 65
        v[:, :, t : t + 4] = now
        if t == T - 4:
            break
        prev = torch.cat(
            [
                v[:, :, t - 1 : t] if t else torch.full_like(now[:, :, :1], -65),
                now[:, :, :3],
            ],
            2,
        )
        sp = ((now >= 0) & (prev < 0)).float()
        for j in [0, 1]:
            w = a[:, j::2].transpose(1, 2) @ sp[:, j::2]
            f[:, :, j + 1, t + 4 :] += (w * gains[:, :, j, None]) @ impulses[
                :, : T - 4 - t
            ]
    return v.numpy().reshape(-1, T)


seeds = [11, 29, 67]
gains = np.arange(1.0, 4.1, 0.5)
if "PART" in os.environ:
    s = seeds[int(os.environ["PART"])]
    for l in ((512, 128) if full else (128, 512)):
        file = out / f"roll-{l}-{s}.npz"
        if file.exists():
            continue
        m = fit(s, l)
        d = stack([C / f"sweep-{i}.npz" for i in range(64)])
        a = [rollout(m, d["x"], d["p"], d["a"] * g, l) for g in gains]
        with file.with_suffix(".tmp").open("wb") as z:
            np.savez_compressed(
                z, short=a, long=rollout(m, d["u"], d["p"][:8], d["a"][:8], l)
            )
        file.with_suffix(".tmp").replace(file)
else:
    d = stack([C / f"sweep-{i}.npz" for i in range(64)])
    for kind, labels in [("short", gains), ("long", range(0, 512, 32))]:
        models = {}
        pairs = []

        def cross(z):
            return (z >= 0) & (np.c_[np.full(len(z), -65), z[:, :-1]] < 0)

        for j, k in enumerate(labels):
            for l in [128, 512]:
                arr = []
                for s in seeds:
                    with np.load(out / f"roll-{l}-{s}.npz") as z:
                        v = z[kind]
                    if kind == "short":
                        a = stats(
                            v[j], d["y"][:, j].reshape(-1, 128), np.arange(1024) // 16
                        )
                    else:
                        b = d["long"].reshape(-1, 1024)
                        sl = slice(k * 2, k * 2 + 64)
                        a = stats(
                            v[:, sl],
                            b[:, sl],
                            np.arange(128) // 16,
                            cross(v)[:, sl],
                            cross(b)[:, sl],
                        )
                    arr.append(a)
                models[f"{l // 2}ms-{k}"] = arr
            pairs.append((f"256ms-{k}", f"64ms-{k}"))
        summarize(kind, models, pairs)
