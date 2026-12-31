"""19H. Frozen predictors on mouse repeats, with the empirical mean as a diagnostic."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t

from base19 import P, C, guard, cells, spikes, write
from test19 import predict, active, rc, features, measure, decode, hybrid, JOBS, SEEDS


def evaluate(r, z):
    a, y = z["a"], z["y"][:, :128].astype(float)
    amps = np.array([round(1000 * v, 1) for v in a])
    aa, yy = a[:3], y[:3]
    order = r["order"]
    assert len(set(order)) == len(order) == len(a)
    groups = []
    queries = []
    for amp in np.unique(amps[3:]):
        idx = sorted(
            np.flatnonzero(amps[3:] == amp) + 3,
            key=lambda i: int(order[i].split("_")[-1]),
        )
        if len(idx) < 2:
            continue
        groups.append((amp, idx, len(queries)))
        queries.append((amp / 1000, yy[:, :15].mean()))
        queries.extend((a[j], y[j, :15].mean()) for j in idx)
    if not groups:
        return []
    q, b = np.array(queries).T
    x = t.Tensor(np.stack([features(aa, yy, i, j)[0] for i, j in queries]))
    mse = predict(JOBS[0], x, b[:, None])[0]
    multi, (prob, cnt, mass, _), *_ = predict(JOBS[5], x, b[:, None])
    v = multi.mean(0)
    adex = active(aa, yy, q, b, 128)[0]["adex_128"]
    near = yy[np.argmin(abs(q[:, None] - aa), axis=1)]
    event = [decode(*args) for args in zip(prob, cnt, mass)]
    models = dict(
        rc=rc(aa, yy, 128, 128)[0] * q[:, None] + b[:, None],
        adex=adex,
        nearest=near - near[:, :15].mean(1, keepdims=True) + b[:, None],
        mse=mse.mean(0),
        multi=v,
        rendered=np.stack(
            [hybrid(v[j], e, q[j], aa, yy, adex[j]) for j, e in enumerate(event)]
        ),
        **{f"mse{s}": m for s, m in zip(SEEDS, mse)},
    )
    result = []
    for amp, idx, k in groups:
        target = y[idx]
        n = len(idx)
        mean = target.mean(0)
        act = np.array([len(spikes(t)) for t in target])
        W = ((target - mean) ** 2).mean()
        meta = dict(
            donor=r["donor"],
            cell=r["cell"],
            kind=r.get("stratum", "5_spiny"),
            pA=amp,
            fit=" ".join(order[:3]),
            test=" ".join(order[j] for j in idx),
            n=n,
            unmatched=int(amp not in amps[:3]),
            regime="active" if act.min() > 0 else "mixed" if act.max() else "silent",
            mean_cross=int(bool(len(spikes(mean)))),
            rest_change=(target[-1, :15] - target[0, :15]).mean(),
            count_change=int(act[-1] - act[0]),
            observed=(act > 0).mean(),
        )
        for name, V in [*models.items(), ("empirical", None), ("event", v)]:
            for mode in ["shared", "measured"]:
                if V is None and mode != "shared":
                    continue
                js = [k] * n if mode == "shared" else list(range(k + 1, k + 1 + n))
                pred = np.tile(mean, (n, 1)) if V is None else V[js]
                rows = []
                for j, p, u in zip(js, pred, target):
                    out = measure(u, p, event[j] if name == "event" else None)
                    pr = float(prob[j]) if name == "event" else float(out["pred"] > 0)
                    rows.append(
                        dict(
                            **out,
                            emitted=int(out["pred"] > 0),
                            hit=int(out["pred"] > 0 and out["count"] > 0),
                            probability=pr,
                            brier=(pr - int(out["count"] > 0)) ** 2,
                            peak_deficit=u.max() - p.max(),
                        )
                    )
                row = dict(
                    **meta, model=name, mode=mode, **pd.DataFrame(rows).mean().to_dict()
                )
                D = ((pred - target) ** 2).mean()
                row["D"] = D
                if mode == "shared":
                    B = ((pred[0] - mean) ** 2).mean()
                    np.testing.assert_allclose(D, W + B, atol=1e-9)
                    row.update(B=B, W=W, S=W * n / (n - 1), E=B - W / (n - 1))
                result.append(row)
    return result


def summarize(df):
    out = []
    for group, mask in dict(
        all=df.n > 0,
        active=df.regime == "active",
        mixed=df.regime == "mixed",
        silent=df.regime == "silent",
        crosses=df.mean_cross == 1,
        three=df.n >= 3,
        unmatched=df.unmatched == 1,
        **{k: df.kind == k for k in df.kind.unique()},
    ).items():
        for (mode, model), g in df[mask].groupby(["mode", "model"]):
            metrics = [
                "D",
                "B",
                "W",
                "S",
                "E",
                "observed",
                "emitted",
                "hit",
                "rmse",
                "rel",
                "probability",
                "brier",
                "peak_deficit",
                "rest_change",
                "count_change",
                "f0.5",
                "f1",
                "f2",
                "f5",
            ]
            h = g.groupby("donor")[metrics].mean()
            row = dict(
                subset=group,
                mode=mode,
                model=model,
                donors=len(h),
                groups=len(g),
                trials=g.n.sum(),
            )
            boot = np.random.default_rng(19001).integers(len(h), size=(10000, len(h)))
            samples = {}
            for key in metrics:
                v = h[key].values
                ok = np.isfinite(v)
                if not ok.any():
                    continue
                num = np.nan_to_num(v)[boot].sum(1)
                den = ok[boot].sum(1)
                samples[key] = np.divide(
                    num, den, out=np.full_like(num, np.nan), where=den > 0
                )
                row[key] = v[ok].mean()
                if key.startswith("f"):
                    row[key + "_support"] = ok.sum()
            if mode == "shared" and model != "empirical" and row["D"] > 0:
                samples["variance_ratio"] = samples["S"] / samples["D"]
                row["variance_ratio"] = row["S"] / row["D"]
            if row["observed"] > 0:
                pos = samples["observed"] > 0
                samples["retention"] = samples["hit"][pos] / samples["observed"][pos]
                row["retention"] = row["hit"] / row["observed"]
            for key, v in samples.items():
                row[key + "_lo"], row[key + "_hi"] = np.nanquantile(v, [0.025, 0.975])
            out.append(row)
    return out


if __name__ == "__main__":
    split = pd.read_csv(P / "split.csv")
    excluded = set(split[split.role != "evaluation"].donor)
    rows = []
    flow = []
    fingerprint = hashlib.sha256(
        b"".join(
            (P / name).read_bytes()
            for name in ["repeat_model.py", "test19.py", "learn.py", "hashes.txt"]
        )
    ).hexdigest()[:12]
    for source in ["fresh", "shift"]:
        for r, z in cells(source):
            guard()
            d = r["donor"]
            if d in excluded:
                continue
            path = C / f"repeats-{fingerprint}-{d}.csv"
            if not path.exists():
                record = evaluate(r, z)
                if record:
                    write(path, record)
            g = pd.read_csv(path) if path.exists() else pd.DataFrame()
            if len(g):
                rows.append(g)
            flow.append(
                dict(
                    donor=d,
                    cell=r["cell"],
                    kind=r.get("stratum", "5_spiny"),
                    source=source,
                    repeats=g.pA.nunique() if len(g) else 0,
                )
            )
    assert len(set(r["donor"] for r in flow)) == len(flow) == 103
    assert {r["donor"] for r in flow if r["source"] == "fresh"} == set(
        split[split.role == "evaluation"].donor
    )
    write(P / "repeat_flow.csv", flow)
    frame = pd.concat(rows, ignore_index=True)
    # The in-sample trial average is not an independent estimator.
    frame.loc[frame.model == "empirical", "E"] = np.nan
    frame.to_csv(P / "repeat_model.csv", index=False)
    summary = summarize(frame)
    write(P / "repeat_model_summary.csv", summary)
    print(
        "Repeat study:", len(rows), "eligible donors,", len(summary), "descriptive rows"
    )
