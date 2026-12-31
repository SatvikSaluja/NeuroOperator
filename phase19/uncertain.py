from test19 import *


def intervals(scope):
    rows = []
    risk = []
    limits = {}
    for arm in (
        ["rc", "multi"]
        if scope not in ["lock", "evaluation"]
        else ["rc", "multi", "mse", "gauss", "mixture"]
    ):

        def collect(group):
            f = np.load(C / f"pred-{group}-{'multi' if arm == 'rc' else arm}.npz")
            y = f["y"]
            v = f["baseline"] if arm == "rc" else f["v"]
            cnt = np.array([len(spikes(q)) for q in y])
            pred = np.array([len(spikes(q)) for q in v])
            soft = arm not in ["rc", "mse"]
            means = f["cnt"] if soft else pred
            probs = f["prob"] if soft else (pred > 0).astype(float)
            sig = f["sigma"] if arm in ["mixture", "gauss"] else f["spread"]
            fields = {}
            for mode in ["constant"] if arm == "rc" else ["constant", "scaled"]:
                scale = np.ones_like(v) if mode == "constant" else 1 + sig
                for label in ["full", "sub"]:
                    mask = np.ones_like(y, bool)
                    if label == "sub":
                        for j, z in enumerate(y):
                            for i in spikes(z):
                                mask[j, max(0, i - 4) : i + 11] = False
                    raw = np.where(mask, abs(v - y) / scale, -np.inf)
                    fields[mode + "_" + label] = (
                        raw.max(1),
                        lambda q, s=scale, m=mask: (
                            2 * q * (s * m).sum(1) / np.maximum(1, m.sum(1))
                        ),
                    )
            fields["count"] = (
                abs(cnt - means),
                lambda q: np.floor(means + q) - np.maximum(0, np.ceil(means - q)) + 1,
            )
            fields["occurrence"] = (
                np.where(cnt > 0, 1 - probs, probs),
                lambda q: (probs <= q).astype(int) + (1 - probs <= q),
            )
            if group != "cal":
                bad = np.sqrt(np.mean((y - v) ** 2, axis=1)) > 8
                for k, x in [
                    ("passive", np.max(abs(f["baseline"] - f["rest"]), 1)),
                    ("event", probs),
                    ("spread", sig.mean(1) if arm != "rc" else np.zeros(len(y))),
                ]:
                    if arm == "rc" and k == "spread":
                        continue
                    risk.append(
                        dict(
                            arm=arm,
                            signal=k,
                            n=len(y),
                            bad=bad.sum(),
                            auroc=roc_auc_score(bad, x)
                            if bad.min() != bad.max()
                            else np.nan,
                            ap=average_precision_score(bad, x) if bad.any() else np.nan,
                        )
                    )
            return fields

        if scope == "lock":
            cal = collect("cal")
            limits[arm] = {
                k: float(np.sort(s.reshape(-1, 2).max(1))[27])
                for k, (s, _) in cal.items()
            }
        else:
            limits = json.load(open(P / "calibration.json"))
            for k, (scores, width) in collect(scope).items():
                q = limits[arm][k]
                a = scores.reshape(-1, 2).max(1) <= q
                rows.append(
                    dict(
                        arm=arm,
                        metric=k,
                        q=q,
                        donors=len(a),
                        hits=a.sum(),
                        coverage=a.mean(),
                        sweep=(scores <= q).mean(),
                        width=width(q).mean(),
                    )
                )
    if scope == "lock":
        dest = P / "calibration.json"
        if dest.exists():
            for k, v in limits.items():
                for name, q in v.items():
                    np.testing.assert_allclose(
                        json.load(open(dest))[k][name], q, atol=1e-5
                    )
        else:
            dest.write_text(json.dumps(limits, indent=2))
    else:
        write(P / f"{scope}_uq.csv", rows)
        write(P / f"{scope}_risk.csv", risk)


def paired(scope):
    a = pd.read_csv(P / f"{scope}_scores.csv")
    out = []
    candidate = a[(a.model == label(JOBS[5])) & (a["mode"] == "hybrid")]
    for name in ["fitted", "adex"]:
        ref = a[a.model == name]
        assert list(zip(candidate.donor, candidate.sweep)) == list(
            zip(ref.donor, ref.sweep)
        )
        idx = np.random.default_rng(19001).integers(
            0, len(ref) // 2, (10000, len(ref) // 2)
        )
        for key in ["rmse", "rel", "count_mae", "f0.5", "f1", "f2", "f5", "occurrence"]:

            def stat(frame):
                def bydonor(z):
                    return np.asarray(z).reshape(-1, 2).sum(1)

                if key == "occurrence":
                    pos = frame["count"] > 0
                    pred = frame.pred > 0
                    num = bydonor(2 * (pos & pred))
                    den = bydonor(pos.astype(int) + pred.astype(int))
                else:
                    v = frame.groupby("donor", sort=False)[key].mean()
                    num = v.fillna(0).values
                    den = v.notna().values
                with np.errstate(invalid="ignore", divide="ignore"):
                    return num.sum() / den.sum(), num[idx].sum(1) / den[idx].sum(1)

            a1, b1 = stat(candidate)
            a0, b0 = stat(ref)
            delta = b1 - b0
            valid = delta[np.isfinite(delta)]
            low, high = (
                np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
            )
            out.append(
                dict(
                    metric=key,
                    comparator=name,
                    donors=len(ref) // 2,
                    hybrid=a1,
                    reference=a0,
                    delta=a1 - a0,
                    lo=low,
                    hi=high,
                    valid=len(valid),
                )
            )
    write(P / f"{scope}_paired.csv", out)


if __name__ == "__main__":
    intervals("lock")
    intervals("evaluation")
    paired("evaluation")
