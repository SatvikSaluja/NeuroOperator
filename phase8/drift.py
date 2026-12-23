from network import *
import base, fit, stress_model as sm

base.T = fit.T = sm.T = 512
ds = [dict(np.load(R / f"check-v1/data/duration16-{i:04}.npz")) for i in range(24)]
x, p, m, y = [np.stack([v[k] for v in ds]) for k in ["x", "p", "weak_m", "weak"]]
sim_time = stack("continuous", 24)["seconds"].sum()
truth = spikes(y)


@torch.no_grad()
def run(net, period):
    # Reconstruct model state through each boundary from exogenous + true delayed spikes.
    z = pack(x, p, torch.float64)
    z[:, :, 7] = torch.linspace(0, 1, 128, dtype=z.dtype).repeat(4)
    a = z.clone()
    h = [None, None]
    n = len(y)
    mat = torch.tensor(m)
    g = torch.tensor(p[:, :, :2] * 50)
    K = torch.tensor(np.stack([base.kernel(e) for e in np.eye(512)[:4]]))
    out = np.empty_like(y)
    before = torch.full((n, 16, 1), -65.0, dtype=z.dtype)
    for t in range(0, 512, 4):
        if t and t % period == 0:
            r = x.copy()
            r[:, :, 1:] += sm.incoming(np.where(np.arange(512) < t, y, -65), m)
            a = pack(r, p, torch.float64)
            a[:, :, 7] = z[:, :, 7]
            for j, cell in enumerate(net):
                u = a[:, j::2, :, :t].reshape(-1, 8, t)
                _, h[j] = cell.blocks(cell.lift(u).transpose(1, 2))
            before = torch.tensor(y[:, :, t - 1 : t])
        v = torch.empty((n, 16, 4), dtype=z.dtype)
        for j, cell in enumerate(net):
            u = a[:, j::2, :, t : t + 4].reshape(-1, 8, 4)
            o, h[j] = cell.blocks(cell.lift(u).transpose(1, 2), h[j])
            v[:, j::2] = cell.read(o.transpose(1, 2)).reshape(n, 8, 4) * 30 - 65
        out[:, :, t : t + 4] = v.numpy()
        event = ((v >= 0) & (torch.cat([before, v[:, :, :3]], 2) < 0)).double()
        before = v[:, :, -1:]
        for j in range(2):
            w = mat[:, j::2].transpose(1, 2) @ event[:, j::2]
            a[:, :, j + 1, t + 4 :] += (w * g[:, :, j, None]) @ K[:, : 508 - t]
    return out


def trim(v, q, b):
    keep = np.ones_like(q, bool)
    values = []
    for i, j, t in np.argwhere(b):
        sl = slice(max(0, t - 4), min(t + 5, 64))
        values.append((((q[i, j, sl] - v[i, j, sl]) ** 2).sum(), i, j, t))
    k = int(np.ceil(len(values) * 0.05))
    for _, i, j, t in sorted(values, reverse=True)[:k]:
        keep[i, j, max(0, t - 4) : t + 5] = False
    e = v - q
    center = lambda a: (
        a - (a * keep).sum(-1, keepdims=True) / keep.sum(-1, keepdims=True)
    )
    rms = lambda a: np.sqrt((keep * a * a).sum(-1) / keep.sum(-1))
    return k, rms(e).mean(), (rms(center(e)) / rms(center(q))).mean()


rows = []
table = []
baseerr = None
for ms in [0, 32, 64, 128]:
    preds = []
    times = []
    for s in seeds:
        check()
        f = C / f"drift{ms}-{s}.npz"
        if not f.exists():
            net = model("frozen", s)
            t = time.perf_counter()
            a = run(net, ms * 2 or 512)
            seconds = time.perf_counter() - t
            if not ms:
                np.testing.assert_allclose(
                    a,
                    np.load(R / f"check-v1/models/duration-weak-online-{s}.npz")["a"],
                    atol=1e-6,
                    rtol=0,
                )
            save(f, lambda w: np.savez_compressed(w, a=a, seconds=seconds))
        d = np.load(f)
        preds.append(d["a"])
        times.append(float(d["seconds"]))
        for j in range(0, 512, 64):
            sl = slice(j, j + 64)
            v = d["a"][..., sl]
            q = y[..., sl]
            k, e, r = trim(v, q, truth[..., sl])
            sc = score(v, q)
            rows.append(
                dict(
                    ms=ms,
                    seed=s,
                    start=j // 2,
                    mV=sc["mV"],
                    relative=sc["relative"],
                    removed=k,
                    trim_mV=e,
                    trim_relative=r,
                    seconds=times[-1],
                )
            )
    a = np.stack(preds)
    if not ms:
        baseerr = a
    total = np.mean(times) + (sim_time if ms else 0)
    table.append(
        dict(
            **summary(ms, a, y, baseerr),
            model_s=np.mean(times) / 24,
            solver_s=sim_time / 24,
            total_s=total / 24,
            speed=sim_time / total,
        )
    )
write("drift", rows)
write("sync", table)
