from base19 import *
import torch as t, torch.nn as nn, torch.nn.functional as F
from neural import features
from scipy.ndimage import gaussian_filter1d

t.set_num_threads(1)
SEEDS = [191, 192, 193]
ARMS = [
    "mse",
    "mae",
    "huber",
    "derivative",
    "quantile",
    "multi",
    "gauss",
    "mixture",
    "survival",
    "process",
]
JOBS = (
    [(m, 96, 96, 24, 300, 0) for m in ARMS]
    + [("multi", n, 96, 24, 300, 0) for n in [4, 8, 12, 24, 48]]
    + [
        ("multi", 96, *u)
        for u in [
            (24, 24, 300, 0),
            (96, 48, 300, 0),
            (96, 24, 900, 0),
            (96, 24, 300, 1),
        ]
    ]
)


def label(job):
    return "-".join(map(str, job))


def split():
    allrows = list(data())
    main = [(r, z) for r, z in allrows if r["group"] in ["phase15", "phase16", "fresh"]]
    shift = [(r, z) for r, z in allrows if r["group"] == "shift"][:21]
    assert len(main) == 172
    groups = dict(
        train=main[:96], diverse=shift, cal=main[96:126], evaluation=main[126:]
    )
    assert len({r["donor"] for v in groups.values() for r, z in v}) == 193
    return groups


def example(z, ids, j):
    a, y = z["a"], z["y"]
    b = y[j, :15].mean()
    return features(a[ids], y[ids], a[j], b)[0], (y[j, :128] - b) / 20, b


def prepare():
    group = split()
    rows = []
    for role, lib in group.items():
        for rank, (r, z) in enumerate(lib):
            guard()
            d = r["donor"]
            rows.append(
                dict(
                    role=role,
                    rank=rank + 1,
                    donor=d,
                    cell=r["cell"],
                    fit=" ".join(r["order"][:3])
                    if role in ["cal", "evaluation"]
                    else "random triples",
                    score=" ".join(r["order"][-2:])
                    if role in ["cal", "evaluation"]
                    else "random query",
                )
            )
            f = C / f"input{d}.npz"
            if f.exists():
                continue
            rng = np.random.default_rng(1919 + d)
            draws = (
                [rng.choice(len(z["a"]), 4, replace=False) for _ in range(96)]
                if role in ["train", "diverse"]
                else [np.array([0, 1, 2, j]) for j in [-2, -1]]
            )
            x, y, b = map(np.stack, zip(*[example(z, i[:3], i[-1]) for i in draws]))
            e = np.zeros_like(y)
            for k, v in enumerate(y):
                e[k, spikes(v * 20 + b[k])] = 1
            save(f, x=x, y=y, b=b, e=e, ids=draws)
    write(P / "split.csv", rows)


class Model(nn.Module):
    def __init__(self, w=24):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(11, w), nn.GELU())
        self.seq = nn.Sequential(
            *[
                nn.Sequential(nn.Conv1d(w, w, 5, dilation=d, padding=2 * d), nn.GELU())
                for d in [1, 4, 16]
            ]
        )
        self.head = nn.Linear(w, 11)
        with t.no_grad():
            self.head.bias[2] = -2
            self.head.bias[4] = -1
            self.head.bias[8] = -5

    def forward(self, x):
        out = self.head(self.seq(self.body(x).transpose(1, 2)).transpose(1, 2))
        v = x[:, :, 3] + out[:, :, 0] * out[:, :, 1].sigmoid()
        return v, out


def event(v, o, arm):
    rate = o[:, :, 8]
    logits = o[:, :, 7]
    mass = logits.log_softmax(1)
    occ = o[:, :, 5].mean(1)
    cnt = F.softplus(o[:, :, 6].mean(1)) + 0.00001
    if arm == "process":
        intensity = F.softplus(rate) + 1e-7
        cnt = intensity.sum(1)
        occ = cnt + t.log(-t.expm1(-cnt))
        logsurv = -intensity
        loghaz = t.log(-t.expm1(logsurv))
        mass = intensity.log().log_softmax(1)
    elif arm == "survival":
        logsurv = F.logsigmoid(-rate)
        loghaz = F.logsigmoid(rate)
        cum = -logsurv.sum(1)
        occ = cum + t.log(-t.expm1(-cum))
    else:
        return occ, cnt, mass, o[:, :, 9].log_softmax(1)
    first = loghaz + t.cumsum(logsurv, 1) - logsurv
    return occ, cnt, mass, first - F.logsigmoid(occ[:, None])


def distribution(v, o, arm):
    s = F.softplus(o[:, :, 2]) + 0.01
    if arm == "mixture":
        m = v + o[:, :, 3]
        u = F.softplus(o[:, :, 4]) + 0.01
        weight = o[:, :, 10].sigmoid()
        return v, s, m, u, weight
    return v, s, v, s, t.zeros_like(v)


def loss(x, y, e, smooth, first, model, arm):
    v, o = model(x)
    err = v - y
    count = e.sum(1)
    active = (count > 0).float()
    if arm == "mae":
        return err.abs().mean()
    if arm == "huber":
        return F.smooth_l1_loss(v, y, beta=0.25)
    if arm == "derivative":
        return err.square().mean() + 0.25 * t.diff(err).square().mean()
    if arm == "quantile":
        q = t.tensor([0.05, 0.5, 0.95])
        z = y[:, :, None] - t.stack(
            [v - F.softplus(o[:, :, 2]), v, v + F.softplus(o[:, :, 3])], 2
        )
        return t.maximum(q * z, (q - 1) * z).mean()
    if arm == "mse":
        return err.square().mean()
    voltage = err.square().mean()
    if arm in ["gauss", "mixture"]:
        mu, s, m, u, w = distribution(v, o, arm)

        def logp(m, s):
            return -0.5 * ((y - m) / s) ** 2 - s.log()

        voltage = -t.logaddexp(
            logp(mu, s) + t.log((1 - w).clamp_min(1e-8)),
            logp(m, u) + t.log(w.clamp_min(1e-8)),
        ).mean()
    occ, cnt, lp, lt = event(v, o, arm)
    if arm == "process":
        return voltage + (cnt - (smooth * (lp + cnt.log()[:, None])).sum(1)).mean()
    return (
        voltage
        + F.binary_cross_entropy_with_logits(occ, active)
        + (cnt - count * cnt.log()).mean()
        - ((lp * smooth).sum(1) / count.clamp_min(1)).mean()
        - (lt * first).sum(1).mean()
    )


def train(job, seed):
    arm, n, draws, w, k, mix = job
    path = C / f"{label(job)}-{seed}.pt"
    if path.exists():
        return
    guard()
    sp = pd.read_csv(P / "split.csv")
    donors = sp.query("role=='train'").donor.tolist()[:n]
    if mix:
        donors = donors[:75] + sp.query("role=='diverse'").donor.tolist()
    arrays = []
    for d in donors:
        with np.load(C / f"input{d}.npz") as f:
            arrays.append([f[key][:draws] for key in ["x", "y", "e"]])
    x, y, e = [t.Tensor(np.concatenate(a)) for a in zip(*arrays)]
    first = e * (e.cumsum(1) == 1)
    smooth, first = [
        t.Tensor(gaussian_filter1d(z.numpy(), 2, axis=1)) for z in [e, first]
    ]
    t.manual_seed(seed)
    net = Model(w)
    opt = t.optim.Adam(net.parameters(), lr=0.003)
    ids = np.random.default_rng(seed).integers(0, len(x), (k, 24))
    begin = time.time()
    hist = []
    for step, index in enumerate(ids, 1):
        if step % 50 == 1:
            guard()
        opt.zero_grad()
        val = loss(x[index], y[index], e[index], smooth[index], first[index], net, arm)
        val.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0:
            hist.append([step, val.item()])
    q = path.with_suffix(".tmp")
    t.save(
        dict(
            net=net.state_dict(),
            seconds=time.time() - begin,
            history=hist,
            seed=seed,
            job=job,
            params=sum(u.numel() for u in net.parameters()),
        ),
        q,
    )
    q.replace(path)
    print(label(job), seed, hist[-1][-1], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        import traceback

        queue = [(j, s) for j in JOBS for s in SEEDS]
        for j, s in queue[int(sys.argv[1]) :: 4]:
            try:
                train(j, s)
            except Exception:
                traceback.print_exc()
