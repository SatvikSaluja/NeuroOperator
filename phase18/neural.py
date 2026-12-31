from passive import *
import torch as t
import torch.nn as nn
from scoring import stats, summarize, pd

t.set_num_threads(1)
seeds = [181, 182, 183]
arms = ["linear", "gru", "tcn", "fno", "gated", "direct", "no_scalar", "derivative"]


def features(a, y, q, b):
    a = np.asarray(a)
    y = y[:, :128]
    g, T, R = rc(a, y, 128, 128)
    z = y - baseline(y)[:, None]
    silent = y.max(1) < 0
    ss = rc(a[silent], y[silent], 128, 128)[0] if silent.any() else g
    j = np.argmin(abs(a - q))
    mismatch = np.mean((z - a[:, None] * g) ** 2) ** 0.5
    x = np.stack(
        np.broadcast_arrays(
            q,
            np.arange(128) / 128,
            (b + 70) / 20,
            q * g / 20,
            T / 30,
            R / 200,
            q * ss / 20,
            a[silent].max(initial=0),
            a[~silent].min(initial=1.5),
            q - a[j],
            z[j] / 20,
        ),
        -1,
    )
    return x, mismatch


class Net(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == "linear":
            self.head = nn.Linear(11, 1)
            return
        self.lift = nn.Linear(11, 24)
        if name == "gru":
            self.core = nn.GRU(24, 24, batch_first=True)
        elif name == "fno":
            self.weights = nn.ParameterList(
                [
                    nn.Parameter(0.03 * t.randn(24, 24, 16, dtype=t.cfloat))
                    for _ in range(2)
                ]
            )
            self.local = nn.ModuleList([nn.Conv1d(24, 24, 1) for _ in range(2)])
        else:
            self.core = nn.Sequential(
                *[
                    nn.Sequential(
                        nn.Conv1d(24, 24, 5, padding=2 * d, dilation=d), nn.GELU()
                    )
                    for d in [1, 4, 16]
                ]
            )
        self.head = nn.Linear(24, 1 if name in ["gru", "tcn", "fno"] else 2)

    def forward(self, x):
        base = x[:, :, 3]
        if self.name == "no_scalar":
            x = x.clone()
            x[:, :, 4:6] = 0
        if self.name == "linear":
            return base + self.head(x).squeeze(-1)
        v = self.lift(x)
        if self.name == "gru":
            v = self.core(v)[0]
        elif self.name == "fno":
            v = v.transpose(1, 2)
            for w, m in zip(self.weights, self.local):
                y = t.einsum("bik,iok->bok", t.fft.rfft(v)[:, :, :16], w)
                v = t.nn.functional.gelu(m(v) + t.fft.irfft(y, n=128))
            v = v.transpose(1, 2)
        else:
            v = self.core(v.transpose(1, 2)).transpose(1, 2)
        out = self.head(v)
        delta = (
            out[:, :, 0]
            if out.shape[-1] == 1
            else out[:, :, 0] * out[:, :, 1].sigmoid()
        )
        return delta if self.name == "direct" else base + delta


def train():
    rng = np.random.default_rng(1803)
    X = []
    Y = []
    for r, z in cells("phase15"):
        a, y = z["a"], z["y"]
        for _ in range(96):
            ids = rng.choice(len(a), 4, replace=False)
            i = ids[:3]
            j = ids[3]
            b = y[j, :15].mean()
            X.append(features(a[i], y[i], a[j], b)[0])
            Y.append((y[j, :128] - b) / 20)
    assert len(X) == 1152
    x, y = [t.Tensor(np.stack(z)) for z in (X, Y)]
    logs = []
    for seed in seeds:
        for name in arms:
            guard()
            path = C / f"{name}-{seed}.pt"
            if not path.exists():
                t.manual_seed(seed)
                model = Net(name)
                opt = t.optim.Adam(model.parameters(), lr=0.003)
                idx = np.random.default_rng(seed).integers(0, len(X), (300, 24))
                start = time.perf_counter()
                history = []
                for k, i in enumerate(idx):
                    opt.zero_grad()
                    p = model(x[i])
                    err = p - y[i]
                    loss = err.square().mean()
                    if name == "derivative":
                        loss = loss + 0.25 * t.diff(err).square().mean()
                    assert t.isfinite(loss)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        model.parameters(), 2, error_if_nonfinite=True
                    )
                    opt.step()
                    if k % 50 == 0 or k == 299:
                        history.append(
                            dict(
                                name=name,
                                seed=seed,
                                k=k + 1,
                                loss=loss.item(),
                                seconds=time.perf_counter() - start,
                            )
                        )
                tmp = path.with_suffix(".tmp")
                t.save(dict(net=model.state_dict(), log=history), tmp)
                tmp.replace(path)
            logs += t.load(path, weights_only=True)["log"]
            print(name, seed, flush=True)
    write(P / "training.csv", logs)


def evaluate(group):
    from active import active

    models = {(m, s): Net(m).eval() for s in seeds for m in arms}
    for (m, s), net in models.items():
        net.load_state_dict(t.load(C / f"{m}-{s}.pt", weights_only=True)["net"])
    rows = []
    for r, z in cells(group):
        d = r["donor"]
        a, y = z["a"], z["y"]
        b = baseline(y[-2:])
        file = C / f"neural{d}.npz"
        x, loss = zip(*[features(a[:3], y[:3], a[j], b[j]) for j in [-2, -1]])
        if not file.exists():
            out, _ = fit(a[:3], y[:3], a[-2:], 128, 128)
            out = {
                k: v + b[:, None]
                for k, v in out.items()
                if k in ["double", "silent_fit", "fitted"]
            }
            out["adex"] = active(a[:3], y[:3], a[-2:], b, 128)[0]["adex_128"]
            with t.no_grad():
                for (m, s), net in models.items():
                    out[f"{m}{s}"] = (
                        net(t.Tensor(np.stack(x))).numpy() * 20 + b[:, None]
                    )
            for m in arms:
                out[m] = np.mean([out[f"{m}{s}"] for s in seeds], axis=0)
            save(file, **out)
        with np.load(file) as f:
            for k, p in f.items():
                for j in [-2, -1]:
                    rows.append(
                        dict(
                            model=k,
                            donor=d,
                            cell=r["cell"],
                            current=a[j],
                            sweep=r["order"][j],
                            fit=64,
                            end=64,
                            section="within",
                            **stats(y[j, :128], p[j]),
                        )
                    )
    prefix = "neural_" + group
    g = pd.DataFrame(rows)
    g.to_csv(P / f"{prefix}_scores.csv", index=False)
    summarize(g, g[g.model == "fitted"], prefix)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    else:
        evaluate(sys.argv[1])
