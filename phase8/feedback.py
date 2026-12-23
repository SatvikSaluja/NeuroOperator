from network import *
from base import kernel
from stress_model import incoming

gains = np.array([1, 2, 3, 3.5, 4, 5])


def penalty(s):
    f = C / f"penalty{s}.pt"
    d = [dict(np.load(R / f"stress-v1/data/train16-{i:04}.npz")) for i in range(64)]
    m = model("frozen", s).float().train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.00015)
    epoch = 0
    if f.exists():
        ck = torch.load(f, weights_only=True)
        epoch = ck["epoch"]
        m.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["opt"])
    for j in range(epoch, 8):
        check()
        rng = np.random.default_rng([s, j])
        opt.param_groups[0]["lr"] = float(
            0.00015 * (0.1 + 0.45 * (1 + np.cos(np.pi * j / 8)))
        )
        for ix in rng.permutation(64).reshape(-1, 8):

            def pick(k):
                return np.stack([d[i][k] for i in ix])

            def target(suffix):
                return np.stack(
                    [d[i][("4.0" if (i + j) % 2 else "1.0") + suffix] for i in ix]
                )

            x, p, y, b = pick("x"), pick("p"), target(""), target("_m")
            z = component(m, imposed(x, p, y, b))
            late = component(m, imposed(x, p, y, b, delay=5))
            loss = (z - torch.FloatTensor((y + 65) / 30)).square().mean() + 0.2 * (
                z - late
            ).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        save(
            f,
            lambda w: torch.save(
                dict(weights=m.state_dict(), epoch=j + 1, opt=opt.state_dict()), w
            ),
        )


@torch.no_grad()
def simulate(m, x, p, b, delay, raw=False):
    z = pack(x, p, torch.float64)
    a = rollout(m, z, p, b, delay)
    t, n = np.divmod(spikes(a).transpose(0, 2, 1).reshape(len(a), -1).argmax(1), 16)
    fired = spikes(a).any((1, 2))
    # A signed external correction cancels the first outgoing spike and reinserts it one bin later.
    u = np.zeros_like(x)
    for i in np.where(fired)[0]:
        for shift, sign in [(0, -1), (1, 1)]:
            j = t[i] + delay + shift
            if j < 128:
                u[i, :, 1 + n[i] % 2, j] = sign * b[i, n[i]]
    v = forecast(m, x + u, p, b, delay)
    diff = spikes(v) != spikes(a)
    if raw:
        return diff, t + delay
    counts = []
    ranks = []
    for i, j in enumerate(t + delay):
        assert not diff[i, :, :j].any()
        counts.append([diff[i, :, j + l : j + l + 8].sum() for l in range(0, 32, 8)])
        # Absolute shifts in the first four pooled output event ranks. Missing ranks right-censored at 64 ms.
        times = [np.where(spikes(q[i]).T)[0] for q in (a, v)]
        ranks.append(
            abs(
                np.diff([np.r_[r[r >= j], np.full(4, 128)][:4] for r in times], axis=0)[
                    0
                ]
            )
            * 0.5
        )
    return a, np.array(counts), np.array(ranks), fired, t


def slope(counts):
    return np.exp(np.log(counts + 0.01) @ np.array([-0.3, -0.1, 0.1, 0.3]))


def crossing(vals):
    for i, k in enumerate(gains):
        if vals[i] >= 1:
            return (
                k if i == 0 else np.interp(1, vals[i - 1 : i + 1], gains[i - 1 : i + 1])
            )
    return np.nan


if __name__ == "__main__":
    rows = []
    curves = []
    bounds = []
    predictions = {}
    for s in seeds:
        penalty(s)
    for setting in [
        "base",
        "low",
        "high",
        "short",
        "long",
        "few",
        "many",
        "mixed",
        "jitter",
        "rollout",
        "penalty",
    ]:
        arm = (
            setting
            if setting in ["mixed", "jitter", "rollout", "penalty"]
            else "frozen"
        )
        d = stack("fb" + (setting if arm == "frozen" else "base"), 12)
        repeat = lambda k: np.repeat(d[k], 6, axis=0)
        x, p = repeat("x"), repeat("p")
        b = repeat("m") * np.tile(gains, 12)[:, None, None]
        results = []
        for s in seeds:
            check()
            f = C / f"gain{setting}{s}.npz"
            if not f.exists():
                a, c, r, h, t = simulate(model(arm, s), x, p, b, int(d["delay"][0]))
                save(f, lambda w: np.savez_compressed(w, a=a, c=c, r=r, h=h, t=t))
            results.append(dict(np.load(f)))
        a, c, r, h = [
            np.stack([v[k].reshape(12, 6, *v[k].shape[1:]) for v in results])
            for k in ["a", "c", "r", "h"]
        ]
        predictions[setting] = (a, d["y"])
        baseline = "mixed" if arm != "frozen" else "base"
        slopes = []
        fail = []
        for i, g in enumerate(gains):
            y = d["y"][:, i]
            for j, s in enumerate(seeds):
                rows.append(
                    dict(
                        setting=setting,
                        seed=s,
                        gain=g,
                        **score(a[j, :, i], y),
                        response=slope(c[j, :, i].mean(0)),
                        perturbed=h[j, :, i].sum(),
                    )
                )
            counts = c[:, :, i].mean((0, 1))
            shift = r[:, :, i].mean((0, 1))
            slopes.append(slope(counts))
            ref, reference = predictions[baseline]
            m = summary(setting, a[:, :, i], y)
            paired = err(a[:, :, i], y) - err(ref[:, :, i], reference[:, i])
            m["effect"], m["low"], m["high"] = ci(paired.mean((0, 2)))
            fail.append(m["mV"] > 10 or m["F1"] < 0.90)
            curves.append(
                dict(
                    gain=g,
                    **m,
                    response=slopes[-1],
                    **{f"bin{j}": v for j, v in enumerate(counts)},
                    **{f"rank{j}": v for j, v in enumerate(shift)},
                )
            )
        bounds.append(
            dict(
                setting=setting,
                predicted={
                    "low": 3,
                    "short": 3,
                    "many": 3,
                    "high": 4,
                    "long": 4,
                    "few": 4,
                }.get(setting, 3.5),
                crossing=crossing(slopes),
                failure=next((g for g, f in zip(gains, fail) if f), np.nan),
            )
        )
        print(bounds[-1], flush=True)
    write("feedback_seed", rows)
    write("gain", curves)
    write("boundary", bounds)
