"""Descriptive only, on already characterized cohorts. See BRIDGE.md."""

from evaluate import C, P, write, guard, responses, weights, metrics, np, torch, csv
import h5py

models = {"baseline": weights}
for arm in ("constant", "cosine"):
    models[arm] = torch.load(P / (arm + ".pt"), weights_only=True)
grid = np.arange(0, 1601, 10)
u = np.zeros((len(grid), 128))
u[:, 16:] = grid[:, None] / 1000
threshold = {}
for arm, states in models.items():
    for kind, s, v in responses(u, u, states):
        if kind == "frozen":
            idx = grid[v[:, 16:].max(1) >= 0]
            threshold[arm, s] = int(idx[0]) if len(idx) else np.inf
write("thresholds", [dict(arm=k[0], seed=k[1], pA=v) for k, v in threshold.items()])


def score(v, y, start=0):
    a = metrics(v, y, start)
    if start:
        b = metrics(v[:, start:], y[:, start:])
        a.update({k: b[k] for k in ("mV", "relative")})
    return {k: a[k] for k in ["mV", "relative", "F1", "obs", "pred", "countMAE"]}


def conditional(cell, amp, y):
    levels = np.unique(amp)
    if len(levels) < 8:
        return
    cal = levels[::2]
    idx = np.isin(amp, levels[1::2])
    test = amp[idx]
    target = y[idx]
    rest = np.broadcast_to(target[:, :16].mean(1, keepdims=True), target.shape)
    wave.append(
        dict(**cell, budget="0", model="rest", n=len(test), **score(rest, target, 16))
    )
    for budget in (2, 4, "all"):
        train = (
            cal
            if budget == "all"
            else cal[np.rint(np.linspace(0, len(cal) - 1, budget)).astype(int)]
        )
        x = np.stack([y[amp == a].mean(0) for a in train])
        nearest = x[abs(test[:, None] - train).argmin(1)]
        interp = np.stack([np.interp(test, train, t) for t in x.T], 1)
        for name, v in [("nearest", nearest), ("linear", interp)]:
            wave.append(
                dict(
                    **cell,
                    budget=str(budget),
                    model=name,
                    n=len(test),
                    **score(v, target, 16),
                )
            )


def native(r, keys):
    d = r["group"].startswith("DANDI")
    out = []
    with h5py.File(C / (r["cell"] + ".nwb")) as f:
        vs = (
            {int(v.attrs["sweep_number"]): v for v in f["acquisition"].values()}
            if d
            else f["acquisition/timeseries"]
        )
        for key in keys:
            row = sweeps[r["cell"], key]
            t = int(row["onset"])
            n = round(int(row["rate"]) * 0.056)
            z = vs[int(row["index"]) if d else key]["data"][t - 1 : t + n]
            out.append(int(((z[:-1] < 0) & (z[1:] >= 0)).sum()))
    return np.array(out)


sweeps = {(r["cell"], r["sweep"]): r for r in csv.DictReader(open(P / "sweeps.csv"))}
wave = []
transfer = []
bins = []
for r in csv.DictReader(open(P / "cells.csv")):
    guard()
    cell = {k: r[k] for k in ["group", "cell"]}
    if not int(r["used"]):
        continue
    with np.load(C / (r["cell"] + ".npz")) as a:
        y, x, tag = a["y"], a["x"], a["tag"]
        steps = tag == "Long Square"
        if steps.any():
            amp = a["amp"][steps]
            conditional(cell, amp, y[steps])
            count = native(r, a["sweep"][steps])
        for arm, states in models.items():
            for kind, s, v in responses(x, y, states):
                if kind != "frozen":
                    continue
                for protocol in np.unique(tag):
                    idx = tag == protocol
                    transfer.append(
                        dict(
                            **cell,
                            protocol=protocol,
                            arm=arm,
                            seed=s,
                            n=int(idx.sum()),
                            **score(v[idx], y[idx]),
                        )
                    )
                if not steps.any():
                    continue
                cut = threshold[arm, s]
                for label, idx in [
                    ("silent", count == 0),
                    ("one", count == 1),
                    ("multiple", count >= 2),
                    ("negative", amp < 0),
                    ("below", (amp >= 0) & (amp < cut)),
                    ("above", amp >= cut),
                ]:
                    if idx.any():
                        bins.append(
                            dict(
                                **cell,
                                arm=arm,
                                seed=s,
                                bin=label,
                                n=int(idx.sum()),
                                native=int(count[idx].sum()),
                                **score(v[steps][idx], y[steps][idx]),
                            )
                        )
for name, rows in [
    ("conditional", wave),
    ("transfer", transfer),
    ("diagnostics", bins),
]:
    write(name, rows)
