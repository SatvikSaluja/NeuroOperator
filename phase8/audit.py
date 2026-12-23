"""No imports from the earlier research pipelines. Compare scalar by scalar."""

from pathlib import Path
import csv, hashlib, json, datetime, warnings
import numpy as np, h5py, torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

torch.set_num_threads(1)
P = Path("phase8")
import os

C = Path("phase7/cache")
R = C / "repro/phase6"
fresh = bool(os.environ.get("AUDIT_FRESH"))
if fresh:
    R = P / "cache/fresh/phase7/cache/repro/phase6"
    C = R.parent / "phase7/cache"
S = [11, 29, 67]


def save(name, rows):
    with (P / f"{name}.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def table(k):
    return list(csv.DictReader(open("phase7/" + k + ".csv")))


tables = {p.stem: table(p.stem) for p in Path("phase7").glob("*.csv")}
index = {}
seen = set()
mismatches = []


def check(t, keys, values):
    tag = t, tuple(keys)
    if tag not in index:
        index[tag] = {
            tuple(r[k] for k in keys): [(j, r)] for j, r in enumerate(tables[t])
        }
    hits = index[tag][tuple(map(str, keys.values()))]
    assert len(hits) == 1, (t, keys)
    j, r = hits[0]
    for k, v in values.items():
        if k not in r:
            continue
        seen.add((t, j, k))
        if str(v) == r[k]:
            continue
        try:
            ok = np.isclose(float(v), float(r[k]), atol=1e-5, rtol=1e-5, equal_nan=True)
        except ValueError:
            ok = False
        if not ok:
            mismatches.append([t, j, k, r[k], str(v)])


def avg(v):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(v)


def spikes(a):
    return np.diff((a >= 0).astype(int), axis=-1, prepend=0) == 1


def pair(u, v, k):
    dist = abs(np.subtract.outer(u, v))
    i, j = linear_sum_assignment(np.where(dist > k, 1e4, dist))
    ok = dist[i, j] <= k
    return i[ok], j[ok]


def voltage(a, y):
    a = a.astype(float)
    y = y.astype(float)
    norm = lambda x: np.linalg.norm(x, axis=-1)
    da = a - a.mean(-1, keepdims=True)
    dy = y - y.mean(-1, keepdims=True)
    good = norm(dy) > 1e-12
    return dict(
        mV=norm(a - y).mean() / np.sqrt(y.shape[-1]),
        center_mV=norm(da - dy).mean() / np.sqrt(y.shape[-1]),
        relative=(norm(da - dy)[good] / norm(dy)[good]).mean()
        if good.any()
        else np.nan,
        raw_relative=(norm(a - y) / norm(y)).mean(),
        constant=np.sum(~good),
    )


def metrics(a, y, start=0, ev=None):
    m = voltage(a, y)
    s, t = [
        x.reshape(-1, x.shape[-1])[:, start:]
        for x in [spikes(a) if ev is None else ev, spikes(y)]
    ]
    hit = np.zeros(3)
    lat = []
    for u, v in zip(s, t):
        if u.any() and v.any():
            u, v = np.where(u)[0], np.where(v)[0]
            hit += [len(pair(u, v, k)[0]) for k in [1, 2, 4]]
            lat.append(abs(u[0] - v[0]) / 2)
    n = s.sum() + t.sum()
    m.update(dict(zip(["F05", "F1", "F2"], 2 * hit / n if n else [np.nan] * 3)))
    return dict(
        **m,
        obs=t.sum(),
        pred=s.sum(),
        countMAE=abs(t.sum(1) - s.sum(1)).mean(),
        both=len(lat),
        latMAE=avg(lat),
    )


def boot(v):
    return (
        np.percentile(
            np.random.default_rng(711).choice(v, (10000, len(v))).mean(1), [2.5, 97.5]
        )
        if len(v)
        else [np.nan] * 2
    )


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


src = json.load(open("phase7/sources.json"))
meta = Path("phase6/stress-v1/data/allen.json")
if fresh:
    meta = P / "cache/metadata.json"
assert digest(meta) == src["metadata_hash"]
lookup = {r["specimen__id"]: r for r in json.load(open(meta))["msg"]}
assert len(set(r["donor"] for r in src["cases"])) == 16
selected = []
donors = {lookup[486940963]["donor__id"]}
for i in sorted(lookup):
    q = lookup[i]
    if (
        q["donor__species"] == "Homo Sapiens"
        and q["structure__layer"] in ("2", "3", "2/3")
        and q["tag__dendrite_type"] == "spiny"
        and q["erwkf__id"]
        and q["donor__id"]
        and q["donor__id"] not in donors
    ):
        selected.append(i)
        donors.add(q["donor__id"])
assert selected[:16] == [r["id"] for r in src["cases"]]
assert [r["split"] for r in src["cases"]] == ["fit"] * 8 + ["test"] * 8
prov = []
data = {"noise": [], "real": []}
for r in src["cases"]:
    i = r["id"]
    db = lookup[i]
    p = C / f"{i}.nwb"
    assert (
        db["donor__id"] == r["donor"]
        and db["erwkf__id"] == int(r["url"].split("/")[-1])
        and db["structure__layer"] == r["layer"]
        and db["tag__dendrite_type"] == "spiny"
        and db["donor__species"] == "Homo Sapiens"
    )
    assert digest(p) == r["sha256"]
    date = str(
        datetime.datetime.fromtimestamp(p.stat().st_mtime, datetime.timezone.utc).date()
    )
    if not fresh:
        assert date == r["date"]
    else:
        date = r["date"]
    with h5py.File(p) as f:
        version = f["nwb_version"][()].decode()
        counts = dict(long=0, noise=0)
        for key, g in f["stimulus/presentation"].items():
            tag = g["aibs_stimulus_name"][()].decode()
            if tag not in ["Long Square", "Noise 1", "Noise 2"]:
                continue
            noise = tag.startswith("Noise")
            counts["noise" if noise else "long"] += 1
            if noise and r["split"] == "fit":
                continue
            rate = int(g["starting_time"].attrs["rate"])
            w = rate // 2000
            current = g["data"][:].astype(float) * 1e12
            if noise:
                j = rate + np.argmax(abs(current[rate:]) > 0.1)
                amp = current[j : j + 112 * w].mean()
            else:
                edges = np.where(abs(np.diff(current)) > 0.01)[0] + 1
                j = edges[-2]
                assert edges[-1] - j == rate
                amp = g["aibs_stimulus_amplitude_pa"][()]
                assert np.isclose(current[j] - current[j - 1], amp, atol=0.01)
            y = (
                f["acquisition/timeseries"][key]["data"][:][
                    j + w * np.arange(-15, 113) - 1
                ].astype(float)
                * 1000
            )
            if not noise:
                with np.load(C / f"{i}.npz") as z:
                    np.testing.assert_array_equal(y, z["y"][list(z["key"]).index(key)])
            if r["split"] == "test":
                data["noise" if noise else "real"].append(
                    (i, tag + " " + key if noise else key, amp, y)
                )
        check(
            "cells",
            dict(cell=i),
            dict(version=version, split=r["split"], used=counts["long"], **counts),
        )
        prov.append(
            dict(
                cell=i,
                split=r["split"],
                donor=r["donor"],
                version=version,
                date=date,
                hash=digest(p),
                url=r["url"],
                **counts,
            )
        )
save("provenance", prov)
for t in ["nofit", "fitted", "noise"]:
    label = "noise" if t == "noise" else "real"
    ids, keys, amps, Y = map(np.array, zip(*data[label]))
    results = {}
    for arm, s in sorted(set((r["model"], int(r["seed"])) for r in tables[t])):
        a = np.load(C / f"{label}-{arm}-{s}.npz")
        pred = a["a"]
        ev = a["events"] if arm == "GLM" else spikes(pred)
        for i in np.unique(ids):
            ix = ids == i
            m = metrics(pred[ix], Y[ix], 16, ev[ix])
            check(t, dict(model=arm, seed=s, cell=i), m)
            results.setdefault((arm, i), []).append(m)
        for j, v in enumerate(ev):
            u, b = np.where(v[16:])[0], np.where(spikes(Y[j])[16:])[0]
            check(
                t + "-curves",
                dict(model=arm, seed=s, cell=ids[j], sweep=keys[j]),
                {
                    "true": len(b),
                    "pred": len(u),
                    "trueHz": len(b) / 0.056,
                    "predHz": len(u) / 0.056,
                    "pA": amps[j],
                    "true_ms": (b[0] + 1) / 2 if len(b) else "",
                    "pred_ms": (u[0] + 1) / 2 if len(u) else "",
                },
            )
    for row in tables[t + "-ci"]:
        method, k = row["method"], row["metric"]

        def means(m):
            return np.array(
                [avg([q[k] for q in results[m, i]]) for i in np.unique(ids)]
            )

        a = method.split("-")
        v = means(a[0]) - (means(a[1]) if len(a) == 2 else 0)
        v = v[np.isfinite(v)]
        lo, hi = boot(v)
        check(
            t + "-ci",
            dict(method=method, metric=k),
            dict(estimate=avg(v), cells=len(v), low=lo, high=hi),
        )
print("human", len(seen), mismatches[:2], flush=True)


def stack(folder, pattern, n, start=0):
    ds = [dict(np.load(folder / pattern.format(i))) for i in range(start, n + start)]
    return {k: np.stack([r[k] for r in ds]) for k in ds[0]}


def saved(folder, name, key="a"):
    return np.stack([np.load(R / f"{folder}/models/{name}-{s}.npz")[key] for s in S])


def error(a, y):
    return np.linalg.norm(a - y, axis=-1).mean(0).reshape(len(y), -1).mean(1) / np.sqrt(
        y.shape[-1]
    )


def spread(a):
    return (a.astype(float).var(0).reshape(a.shape[1], -1).mean(1)) ** 0.5


def alerts(v, b, c):
    flag = v >= c
    return dict(
        cut=c,
        n=len(v),
        bad=sum(b),
        caught=sum(b & flag),
        miss=sum(b & ~flag),
        false_alarm=sum(~b & flag),
        all_flag_false=sum(~b),
    )


def keys(t, name, a, y, **extra):
    scores = [metrics(q, y) for q in a] if t != "drift" else [voltage(q, y) for q in a]
    check(
        t,
        {"case": name},
        dict(
            **{k: avg([m[k] for m in scores]) for k in scores[0]},
            **alerts(spread(a), error(a, y) > 10, cut),
            **extra,
        ),
    )


stress = "stress-v1"
ck = "check-v1"
d = stack(R / stress / "data", "cal16-{:04}.npz", 32)
v = []
b = []
for k in ["0.25", "0.5", "1.0", "2.0", "4.0"]:
    a = saved(stress, "cal-16-" + k + "-frozen")
    v.extend(spread(a))
    b.extend(error(a, d[k]) > 10)
v, b = np.array(v), np.array(b)
cut = sorted(v[b])[sum(b) // 10]
check("calibration", {}, alerts(v, b, cut))
for arm in ["tune", "scratch"]:
    a = np.stack([np.load(C / f"real-{arm}-{s}.npz")["a"] for s in S])
    keys("subgroups", "Allen-" + arm, a, np.stack([r[-1] for r in data["real"]]))


def forward(x, p, weights):
    z = np.zeros((len(x), 128, 8))
    z[:, :, 0] = x[:, 0]
    t = np.arange(128) * 0.5
    tau = np.log(10) / 1.8
    kernel = (np.exp(-t / 5) - np.exp(-2 * t)) / (np.exp(-tau / 5) - np.exp(-2 * tau))
    for j in range(2):
        z[:, :, j + 1] = (
            np.array([np.convolve(v, kernel)[:128] for v in x[:, j + 1]])
            * p[:, j, None]
            * 50
        )
    z[:, :, 3:7] = (p[:, None] - 1) * 6
    z[:, :, 7] = np.arange(128) / 127

    def lin(x, n):
        return torch.nn.functional.linear(
            x, weights[n + ".weight"].squeeze(-1), weights[n + ".bias"]
        )

    u = lin(torch.FloatTensor(z), "lift")
    h = torch.zeros(len(x), 24)
    seq = []
    for t in range(128):

        def gate(k, x):
            return torch.nn.functional.linear(
                x,
                weights["blocks.weight_" + k + "_l0"],
                weights["blocks.bias_" + k + "_l0"],
            ).chunk(3, 1)

        r, g, m = gate("ih", u[:, t])
        b, c, l = gate("hh", h)
        f = (g + c).sigmoid()
        h = h * f + (1 - f) * (m + (r + b).sigmoid() * l).tanh()
        seq.append(lin(h, "read")[:, 0])
    return torch.stack(seq, 1).numpy() * 30 - 65


def weight(folder, name, key):
    return torch.load(folder / name, weights_only=True)[key]


def w(arm, s):
    return (
        weight(R / "long-v2/models", f"0-{s}-9216.pt", "weights")
        if arm == "frozen"
        else weight(C, f"layer-tune-{s}.pt", "net")
    )


l = stack(C, "L5-test-{}.npz", 32)
y = l["y"].reshape(-1, 128)


def burst(y):
    return np.array([np.any(np.diff(np.where(z)[0]) <= 20) for z in spikes(y)])


for arm in ["tune", "frozen"]:
    a = np.load(C / f"layer-{arm}.npz")["a"]
    keys("layer", arm + "-L5", a, y)
    keys("layer", arm + "-L2", a, stack(C, "L2-test-{}.npz", 32)["y"].reshape(-1, 128))
    fires = spikes(y).any(-1)
    for k, z in [
        ("burst", burst(y)),
        ("silent", ~fires),
        ("other", fires & ~burst(y)),
    ] + [
        (k, np.arange(128) % 4 == i)
        for i, k in enumerate(["step", "ramp", "noise", "synaptic"])
    ]:
        keys("layer", arm + "-" + k, a[:, z], y[z])
    d = stack(C, "ca{}.npz", 32, 32)
    a = np.stack(
        [forward(np.vstack(d["x"]), d["p"].repeat(4, 0), w(arm, s)) for s in S]
    )
    ys = d["y"].transpose(1, 0, 2, 3).reshape(2, -1, 128)
    v1, v2 = [error(a, q).reshape(32, 4).mean(1) for q in ys]
    idx = np.random.default_rng(711).integers(32, size=(10000, 32))
    lo, hi = np.percentile(1 - v2[idx].sum(1) / v1[idx].sum(1), [2.5, 97.5])
    for k, q in zip(["intact", "off"], ys):
        keys(
            "calcium",
            arm + "-" + k,
            a,
            q,
            bursts=sum(burst(q)),
            off_reduction=1 - v2.sum() / v1.sum(),
            low=lo,
            high=hi,
        )
d = stack(R / "cells-v1/data", "threshold-{:04}.npz", 16)
for i, k in enumerate(["65", "98", "102", "150", "high"]):
    x = np.zeros((16, 3, 128))
    x[:, 0, 12:112] = d["levels"][:, i, 0, None]
    for arm in ["frozen", "target", "random"]:
        a = np.stack(
            [
                forward(
                    x,
                    d["p"][:, 0],
                    w(arm, s)
                    if arm == "frozen"
                    else weight(R / "threshold-v2/models", f"0-{arm}-{s}.pt", "state"),
                )
                for s in S
            ]
        )
        keys("threshold", arm + k, a, d["y"][:, i, 0])
d = stack(R / ck / "data", "duration16-{:04}.npz", 24)
for k in ["weak", "strong"]:
    for label, a in [
        ("continuous", saved(ck, "duration-" + k + "-online")),
        (
            "reset",
            np.concatenate(
                [np.load(C / f"{k}{i}.npz")["a"] for i in range(0, 512, 128)], -1
            ),
        ),
    ]:
        for size in (32, 128):
            for j in range(0, 512, size):
                keys(
                    "drift",
                    f"{k}-{label}-{size // 2}ms-{j // 2}",
                    a[..., j : j + size],
                    d[k][..., j : j + size],
                )
d = stack(R / ck / "data", "shallow16-{:04}.npz", 24)
for k in ["10", "15", "20", "25", "30"]:
    keys("range", "online" + k, saved(ck, "shallow-" + k + "-online"), d[k])
    keys("range", "clip" + k, np.load(C / f"clip{k}.npz")["a"], d[k])
d = stack(R / stress / "data", "general16-{:04}.npz", 24)
for k in ["low", "base", "high", "short", "long"]:
    m = d[k + "_m"]
    cycles = np.einsum("bij,bji->b", (m > 0).astype(float), (m > 0).astype(float)) / 2
    for g in [1, 4]:
        a = (
            saved(stress, "general-16-" + k + "-frozen")
            if g == 1
            else np.load(C / f"strong{k}.npz")["a"]
        )
        y = d[k] if g == 1 else stack(C, "topo{}.npz", 24)[k]
        keys("feedback", k + "-" + str(g), a, y)
        check(
            "loops",
            {"case": k + "-" + str(g)},
            dict(mean_pairs=cycles.mean(), rho=spearmanr(cycles, error(a, y))[0]),
        )
print("partial", len(seen), mismatches[:4], flush=True)
d = stack(R / stress / "data", "test16-{:04}.npz", 64)
for k in ["1.0", "4.0"]:
    for arm in ["mixed", "jitter", "rollout", "frozen", "forced"]:
        forced = arm == "forced"
        a = saved(
            stress,
            "test-16-" + k + "-" + ("frozen" if forced else arm),
            "forced" if forced else "a",
        )
        y = d[k]
        keys("feedback", k + arm, a, y)
        if arm not in ("frozen", "forced"):
            continue
        en = np.zeros((64, 5))
        for z in a:
            for j in range(len(y)):
                for q, v in zip(z[j], y[j]):
                    u, b = np.where(spikes(q))[0], np.where(spikes(v))[0]
                    ii, jj = pair(u, b, 2)
                    masks = []
                    for times in [
                        np.setdiff1d(b, b[jj]),
                        np.setdiff1d(u, u[ii]),
                        np.setxor1d(u[ii], b[jj]),
                        np.intersect1d(u[ii], b[jj]),
                    ]:
                        masks.append(
                            np.any(
                                abs(np.subtract.outer(np.arange(128), times)) <= 4, 1
                            )
                        )
                    lab = np.select(masks, [0, 1, 2, 3], 4)
                    en[j] += np.bincount(lab, (q - v) ** 2, minlength=5)
        check(
            "partition",
            {"case": k + arm},
            dict(
                zip(
                    ["missed", "extra", "shift", "aligned", "background"],
                    en.sum(0) / en.sum(),
                )
            ),
        )
        if k == "4.0" and arm == "frozen":
            frac = en / en.sum(1)[:, None]
            lab = np.select(
                [
                    frac[:, :2].sum(1) >= 0.5,
                    frac[:, 2] >= 0.5,
                    frac[:, 3:].sum(1) >= 0.5,
                ],
                ["unmatched", "shift", "remainder"],
                "mixed",
            )
            for name in np.unique(lab):
                keys("subgroups", name, a[:, lab == name], y[lab == name])


def grid(arm, ix):
    r = R / "grid-v1"
    d = [dict(np.load(r / f"data/fast-{i}-{n}.npz")) for i, n in ix]
    y = np.stack([np.load(r / f"data/ref-{i}-{n}.npz")["y"].sum(0) for i, n in ix])
    q = np.stack([v["q"] for v in d])
    g = np.array([n for i, n in ix])
    if arm in ["Q2", "F20Scaled"]:
        return (q if arm == "Q2" else np.stack([v["f"] for v in d])).sum(1)[None], y
    z = q * np.array([2000.0, 400.0])[None, :, None]
    cond = (np.stack([v["p"][:4] for v in d]) - [1, 1, 26, 52]) / [0.4, 0.4, 4, 5]
    x = np.zeros((len(q), 9, 80))
    x[:, :2] = z
    x[:, 2:4, 1:] = np.diff(z, axis=2)
    x[:, 4:8] = cond[:, :, None]
    if arm == "clock":
        x[:, 8] = np.log2(g / 40)[:, None]
    preds = []
    for s in S:
        h = torch.FloatTensor(x)
        weights = weight(r / "models", f"{arm}-{s}.pt", "state")
        for i in [0, 2, 4, 6]:
            h = torch.nn.functional.conv1d(
                h,
                weights[f"{i}.weight"],
                weights[f"{i}.bias"],
                padding=2 if i < 6 else 0,
            )
            if i < 6:
                h = torch.nn.functional.silu(h)
        scale = np.ones(len(g)) if arm != "scaled" else (40 / g) ** 2
        preds.append(
            (
                q
                + (
                    h
                    * torch.FloatTensor(
                        scale[:, None, None]
                        * np.array([0.00002, 0.0001])[None, :, None]
                    )
                ).numpy()
            ).sum(1)
        )
    return np.stack(preds), y


def risk(a, y):
    return (
        np.array(
            [
                avg([voltage(v, q)["relative"] for v in group])
                for group, q in zip(a.transpose(1, 0, 2), y)
            ]
        )
        > 0.05
    )


a, y = grid("clock", [(i, n) for i in range(96, 120) for n in [40, 160]])
b = risk(a, y)
c = sorted(spread(a)[b])[sum(b) // 10] if b.any() else np.percentile(spread(a), 90)
for n in [40, 80, 160, 320]:
    for arm in ["blind", "clock", "scaled", "Q2", "F20Scaled"]:
        a, y = grid(arm, [(i, n) for i in range(120, 184)])
        m = [voltage(q, y) for q in a]
        check(
            "grid",
            dict(grid=n, arm=arm),
            {
                out: avg([v[k] for v in m])
                for k, out in [
                    ("mV", "RMSE"),
                    ("relative", "relative"),
                    ("raw_relative", "raw_relative"),
                ]
            },
        )
        if arm == "clock":
            check("grid-risk", dict(grid=n), alerts(spread(a), risk(a, y), c))
save(
    "audit",
    [
        dict(
            table=t,
            rows=len(rows),
            rows_checked=len({i for name, i, k in seen if name == t}),
            fields=sum(name == t for name, i, k in seen),
            mismatches=sum(v[0] == t for v in mismatches),
        )
        for t, rows in sorted(tables.items())
    ],
)
(P / "mismatches.json").write_text(json.dumps(mismatches, indent=2) + "\n")
print(len(seen), len(mismatches), mismatches[:4])
