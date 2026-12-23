"""Fixed-endpoint optimization study. See LONG.md."""

import sys

sys.path.insert(0, "phase8")
import shared

shared.P = shared.Path("phase9")
import time
from cell import dataset, forward, load
from shared import C, check, features, np, save, score, seeds, stack, torch, write
from common import metrics


def data(start, end):
    cases = [
        np.load(C / (f"depth{i}.npz" if i < 448 else f"long9{i}.npz"))
        for i in range(start, end)
    ]
    x, p, y = [np.stack([c[k] for c in cases]) for k in ("x", "p", "y")]
    for c in cases:
        c.close()
    return features(np.vstack(x), p.repeat(4, 0)), np.vstack(y)


def path(n, s, step):
    if step == 2400:
        return C / f"depth-512-{s}-2400.pt"
    return C / f"long9-{n}-{s}-{step}.pt"


def train(s):
    x, y = dataset()[:2]
    extra, target = data(0, 448)
    x = torch.cat([x, extra])
    y = torch.cat([y, torch.FloatTensor((target + 65) / 30)])
    for n in ("constant", "cosine"):
        check()
        m = load("adapt", s, True)
        opt = torch.optim.Adam(m.parameters(), lr=0.002)
        start, hist, elapsed = 0, [], 0
        for step in (7200, "resume", 2400):
            if path(n, s, step).exists():
                ck = torch.load(path(n, s, step), weights_only=True)
                m.load_state_dict(ck["state"])
                opt.load_state_dict(ck["opt"])
                start, hist, elapsed = ck["step"], ck["hist"], ck["seconds"]
                break
        t = time.perf_counter()
        for j in range(start, 7200):
            if j % 100 == 0:
                check()
            assert start >= 2400
            if n == "cosine":
                opt.param_groups[0]["lr"] = 0.0001 + 0.00095 * (
                    1 + float(np.cos(np.pi * (j - 2400) / 4799))
                )
            idx = np.random.default_rng([s, j]).integers(4 * 512, size=16)
            pred = forward(m, "adapt", (x[idx], None, None, None))[0]
            loss = torch.nn.functional.mse_loss(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            hist.append(loss.item())
            if (j + 1) % 100 == 0:
                ck = dict(
                    step=j + 1,
                    state=m.state_dict(),
                    opt=opt.state_dict(),
                    seconds=elapsed + time.perf_counter() - t,
                    hist=hist,
                )
                for key in [j + 1, "resume"] if j + 1 in (7200,) else ["resume"]:
                    save(path(n, s, key), lambda f: torch.save(ck, f))


if sys.argv[2] != "score":
    train(seeds[int(sys.argv[2])])
    sys.exit()

check()
x, y = data(448, 576)
assert (y.std(-1) > 1e-12).all()
draws = np.random.default_rng(914).integers(128, size=(10000, 128))
weights = np.array([np.bincount(d, minlength=128) for d in draws], float)
weights = np.vstack([np.ones(128), weights])
rows, pairs, stats = [], [], {}
with torch.no_grad():
    for n in ("constant", "cosine"):
        for step in [2400, 7200] if n == "constant" else [7200]:
            arm = f"{n}-{step}"
            stats[arm] = []
            for s in seeds:
                check()
                m = load("adapt", s, True).eval()
                ck = torch.load(path(n, s, step), weights_only=True)
                assert ck["step"] == step
                m.load_state_dict(ck["state"])
                v = forward(m, "adapt", (x, None, None, None))[0].numpy() * 30 - 65
                save(
                    C / f"pred-{arm}-{s}.npz",
                    lambda f: np.savez_compressed(f, v=v, y=y),
                )
                for k, drive in enumerate(("step", "ramp", "noise", "synaptic", "all")):
                    sl = slice(k, None, 4) if k < 4 else slice(None)
                    rows.append(
                        dict(
                            arm=arm,
                            seed=s,
                            drive=drive,
                            seconds=ck["seconds"],
                            **score(v[sl], y[sl]),
                        )
                    )
                profile = []
                for i in range(0, len(y), 4):
                    r = metrics(v[i : i + 4], y[i : i + 4])
                    total = r["obs"] + r["pred"]
                    profile.append(
                        [
                            r["mV"],
                            r["relative"],
                            round(r["F1"] * total) if total else 0,
                            total,
                        ]
                    )
                t = weights @ np.array(profile)
                assert (t[:, 3] > 0).all()
                stats[arm].append(np.column_stack([t[:, :2] / 128, t[:, 2] / t[:, 3]]))
            stats[arm] = np.mean(stats[arm], axis=0)
write("long_scores", rows)
a, b, c = stats
for arm, control in [(b, a), (c, a), (c, b)]:
    for k, metric in enumerate(("mV", "relative", "F1")):
        diff = stats[arm][:, k] - stats[control][:, k]
        lo, hi = np.quantile(diff[1:], [0.05 / 18, 1 - 0.05 / 18])
        pairs.append(
            dict(
                arm=arm,
                control=control,
                metric=metric,
                estimate=stats[arm][0, k],
                reference=stats[control][0, k],
                delta=diff[0],
                low=lo,
                high=hi,
            )
        )
write("long_pairs", pairs)
