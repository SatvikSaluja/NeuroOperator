from bench import *
import train as tr, stats12 as st
from train import torch, nn

st.P = P
rates = [0.5, 1, 2, 4, 8, 16]
t = torch.arange(128) * 0.5
kernel = torch.exp(-t / 5) - torch.exp(-t / 0.5)
peak = np.log(10) / 1.8
K = torch.stack(
    [torch.roll(kernel, j) * (torch.arange(128) >= j) for j in range(128)]
) / (np.exp(-peak / 5) - np.exp(-peak / 0.5))


def dataset(start, n):
    z = [np.load(C / f"cont-{i}.npz") for i in range(start, start + n)]
    return (
        np.vstack([a["x"] for a in z]),
        np.repeat([a["p"] for a in z], 2, 0),
        np.vstack([a["y"] for a in z]),
    )


def sample(x, r):
    grid = np.arange(int(64 * r) + 1) / r
    currents = np.stack([np.interp(grid, np.arange(2560) * 0.025, u) for u in x[:, 0]])
    i, k, j = np.nonzero(x[:, 1:])
    return currents, (i, k, j * 0.025, x[i, k + 1, j])


def prepare(raw, p, r):
    u, (i, k, stamp, w) = raw
    # All sampling knots are on the 16 kHz quadrature grid.
    fine = np.stack(
        [np.interp(np.arange(1025) / 16, np.arange(u.shape[1]) / r, a) for a in u]
    )
    x = np.zeros((len(p), 3, 128))
    x[:, 0] = ((fine[:, :-1] + fine[:, 1:]) / 2).reshape(len(p), 128, 8).mean(2)
    f = features(x, p, 2)
    lag = stamp * 2 % 1
    a = np.column_stack([lag, k, w * 50, (p[i] - 1) * 6])
    idx = (i * 2 + k) * 128 + (stamp * 2).astype(int)
    return (
        f,
        torch.tensor(a, dtype=torch.float32),
        torch.tensor(idx),
        torch.tensor(w * p[i, k] * 50, dtype=torch.float32),
    )


def forward(m, h, d, r):
    f, a, idx, w = d
    q = a[:, 0]
    if h == "near":
        z = (q >= 0.5).float()
    elif h == "linear":
        z = q
    else:
        z = q + q * (1 - q) * torch.tanh(h(a).flatten())
    impulses = f.new_zeros(len(f) * 256)
    impulses.scatter_add_(0, idx, w * (1 - z))
    impulses.scatter_add_(0, idx + 1, w * z)
    x = f.clone()
    x[:, 1:3] = impulses.reshape(len(f), 2, 128) @ K
    y = nn.functional.pad(m(x), (1, 0))
    pos = torch.arange(1, int(64 * r) + 1) * 2 / r
    return torch.lerp(y[:, pos.long()], y[:, pos.ceil().long()], pos % 1)


def ref(y, r):
    return np.stack(
        [
            np.interp(np.arange(1, int(64 * r) + 1) / r, np.arange(1, 2561) * 0.025, v)
            for v in y
        ]
    )


def fit(s, r, m):
    torch.manual_seed(s)
    h = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 1))
    opt = torch.optim.Adam(h.parameters(), lr=0.003)
    ck = C / f"lag-{s}-{r}.pt"
    start = 0
    elapsed = 0
    if ck.exists():
        start, state, o, elapsed = torch.load(ck, weights_only=False)
        h.load_state_dict(state)
        opt.load_state_dict(o)
    if start == 600:
        return h, elapsed
    x, p, y = dataset(916000, 64)
    target = torch.FloatTensor((ref(y, r) + 65) / 30)
    f, a, idx, w = prepare(sample(x, r), p, r)
    offsets = idx.reshape(-1, 12) % 256
    then = time.perf_counter()
    for j in range(start, 600):
        if j % 50 == 0:
            tr.guard()
        ix = np.random.default_rng([j, s]).integers(len(x), size=16)
        ids = offsets[ix] + 256 * torch.arange(16)[:, None]
        d = (
            f[ix],
            a.reshape(-1, 12, 7)[ix].reshape(-1, 7),
            ids.flatten(),
            w.reshape(-1, 12)[ix].flatten(),
        )
        loss = (forward(m, h, d, r) - target[ix]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (j + 1) % 100 == 0:
            secs = elapsed + time.perf_counter() - then
            torch.save(
                (j + 1, h.state_dict(), opt.state_dict(), secs), ck.with_suffix(".tmp")
            )
            ck.with_suffix(".tmp").replace(ck)
    return h, secs


def score(v, y, r):
    def events(z):
        return (z >= 0) & (np.c_[np.full(len(z), -65), z[:, :-1]] < 0)

    a, b = events(v), events(y)
    out = st.stats(v, y, np.arange(64) // 2, a, b)
    for k, tol in enumerate([1, 0.5]):
        out[:, 3 + k] = 0
        for j, (u, w) in enumerate(zip(a, b)):
            s, t = map(np.flatnonzero, (u, w))
            i = l = 0
            while i < len(s) and l < len(t):
                if s[i] < t[l] - int(tol * r):
                    i += 1
                elif t[l] < s[i] - int(tol * r):
                    l += 1
                else:
                    out[j // 2, 3 + k] += 2
                    i += 1
                    l += 1
    return out


if "SEED" in os.environ:
    s = int(os.environ["SEED"])
    m = model(s).requires_grad_(False)
    for r in [1, 4]:
        print(s, r, fit(s, r, m)[1], flush=True)
else:
    from controls import Control

    x, p, y = dataset(917000, 32)
    costs = []
    arms = {}
    pairs = []
    for s in [11, 29, 67]:
        m = model(s).requires_grad_(False)
        nets = {"nearest": (m, "near"), "linear": (m, "linear")}
        for a in ["tcn", "fno"]:
            z = Control(a)
            z.load_state_dict(
                torch.load(C / f"{a}-{s}-512-30000.pt", weights_only=False)[1]
            )
            nets[a] = (z.eval(), "linear")
        for r in [1, 4]:
            h, sec = fit(s, r, m)
            nets["learn" + str(r)] = (m, h)
        with torch.no_grad():
            for r in rates:
                raw = sample(x, r)
                for name, (net, h) in nets.items():

                    def run():
                        return forward(net, h, prepare(raw, p, r), r).numpy() * 30 - 65

                    v = run()
                    arms.setdefault(f"{name}@{r}", []).append(score(v, ref(y, r), r))
                    if r in (1, 4):
                        ts = []
                        for j in range(10):
                            now = time.perf_counter()
                            run()
                            ts.append((time.perf_counter() - now) / 64)
                        costs.append(
                            dict(model=name, rate=r, seed=s, seconds=np.median(ts))
                        )
    for r in rates:
        for k in (1, 4):
            for a in ["nearest", "linear", "tcn", "fno"]:
                pairs.append((f"learn{k}@{r}", f"{a}@{r}"))
    st.save("continuous_cost.csv", costs)
    st.summarize("continuous", arms, pairs)
