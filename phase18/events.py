from neural import *
from scoring import match
from scipy.ndimage import gaussian_filter1d


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        base = Net("gated")
        self.lift = base.lift
        self.core = base.core
        self.head = nn.Linear(24, 4)
        with t.no_grad():
            self.head.bias[2] = -5

    def forward(self, x):
        z = self.core(self.lift(x).transpose(1, 2)).transpose(1, 2)
        v, g, r, p = self.head(z).unbind(-1)
        return x[:, :, 3] + g.sigmoid() * v, r, p.mean(-1)


@t.enable_grad()
def fit_heads():
    rng = np.random.default_rng(1803)
    X = []
    Y = []
    E = []
    for r, z in cells("phase15"):
        a, y = z["a"], z["y"]
        for _ in range(96):
            ids = rng.choice(len(a), 4, replace=False)
            i = ids[:3]
            j = ids[3]
            b = y[j, :15].mean()
            X.append(features(a[i], y[i], a[j], b)[0])
            Y.append((y[j, :128] - b) / 20)
            e = np.zeros(128)
            e[spikes(y[j, :128])] = 1
            E.append(gaussian_filter1d(e, 2))
    x, y, e = [t.Tensor(np.stack(z)) for z in [X, Y, E]]
    nets = []
    for seed in seeds:
        guard()
        t.manual_seed(seed)
        model = Joint()
        opt = t.optim.Adam(model.parameters(), lr=0.003)
        path = C / f"events{seed}.pt"
        if not path.exists():
            for i in np.random.default_rng(seed).integers(0, len(x), (300, 24)):
                opt.zero_grad()
                p, r, o = model(x[i])
                loss = (
                    (p - y[i]).square().mean()
                    + (r.exp() - e[i] * r).sum(1).mean()
                    + nn.functional.binary_cross_entropy_with_logits(
                        o, (e[i].sum(1) > 0).float()
                    )
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
                opt.step()
            tmp = path.with_suffix(".tmp")
            t.save(model.state_dict(), tmp)
            tmp.replace(path)
        model.load_state_dict(t.load(path, weights_only=True))
        nets.append(model.eval())
    return nets


@t.no_grad()
def main():
    nets = fit_heads()
    rows = []
    events = []
    for r, z in cells():
        a, y = z["a"], z["y"]
        d = r["donor"]
        for j in [-2, -1]:
            b = y[j, :15].mean()
            x, _ = features(a[:3], y[:3], a[j], b)
            v, rate, o = zip(*[n(t.Tensor(x)[None]) for n in nets])
            prob = t.stack(o).sigmoid().mean().item()
            rates = t.stack(rate).exp().mean(0)[0].numpy()
            p = t.stack(v).mean(0)[0].numpy() * 20 + b
            ids = []
            for k in range(max(1, round(sum(rates))) if prob >= 0.5 else 0):
                i = rates.argmax()
                ids.append(i)
                rates[max(i - 3, 0) : i + 4] = -np.inf
            ids = np.sort(ids)
            true = spikes(y[j, :128])
            base = dict(donor=d, sweep=r["order"][j], fit=64, end=64, section="within")
            events.append(
                dict(
                    **base,
                    prob=prob,
                    reference=" ".join(map(str, true)),
                    prediction=" ".join(map(str, ids)),
                )
            )
            s = stats(y[j, :128], p)
            rows.append(dict(model="joint_voltage", **base, **s))
            s.update(
                pred=len(ids),
                count_mae=abs(len(ids) - len(true)),
                latency=0.5 * abs(ids[0] - true[0]) if len(ids) * len(true) else np.nan,
            )
            s.update(
                rate_mae=s["count_mae"] * 2000 / 128,
                rate_rel=s["count_mae"] / len(true) if len(true) else np.nan,
            )
            for tol in [0.5, 1, 2, 5]:
                tp = match(true, ids, 2 * tol)
                n = len(ids) + len(true)
                s[f"f{tol}"] = 2 * tp / n if n else np.nan
                s[f"hit{tol}"] = tp
            rows.append(dict(model="joint_events", **base, **s))
    write(P / "events.csv", events)
    write(P / "event_scores.csv", rows)
    summarize(
        pd.DataFrame(rows),
        pd.read_csv(P / "passive_scores.csv").query("model=='fitted'"),
        "events",
    )


if __name__ == "__main__":
    main()
