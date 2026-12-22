"""One evaluation of the frozen schedule cohort, paired by independent event seed."""

import csv

import matplotlib.pyplot as plt
from grid_fit import (
    arms,
    build,
    collect,
    encode,
    key,
    np,
    relative,
    root,
    seeds,
    time,
    torch,
)


def write(table, rows):
    with (root / (table + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def main():
    nets = {}
    meta = []
    for a in arms:
        nets[a] = []
        for s in seeds:
            z = torch.load(key(a, s), weights_only=True)
            m = build()
            m.load_state_dict(z["state"])
            nets[a].append(m.eval())
            meta.append(
                dict(
                    arm=a,
                    seed=s,
                    epoch=z["epoch"],
                    validation40=z["history"][z["epoch"] - 1][0],
                    validation160=z["history"][z["epoch"] - 1][1],
                    seconds=z["seconds"],
                )
            )
    write("training", meta)
    boot = np.random.default_rng(12973).integers(64, size=(10000, 64))
    rows = []
    cases = []
    pairs = []
    seedrows = []
    grids = [40, 80, 160, 320]
    for n in grids:
        d = collect(range(120, 184), [n])
        y = d["y"]
        pred = {"Q2": [d["q"]], "F20Scaled": [d["f"]]}
        times = {"Q2": d["qcost"].mean(), "F20Scaled": d["fcost"].mean()}
        for a in arms:
            pred[a] = []
            elapsed = []
            for m in nets[a]:
                x, b = encode(d, a)
                m(x)
                start = time.perf_counter()
                for _ in range(20):
                    x, b = encode(d, a)
                    yp = d["q"] + (m(x) * b).numpy()
                elapsed.append((time.perf_counter() - start) / 20 / len(y))
                pred[a].append(yp)
            times[a] = times["Q2"] + np.mean(elapsed)
        errs = {}
        for a, forecasts in pred.items():
            vals = []
            peak = []
            spec = []
            layer = []
            for j, r in enumerate(forecasts):
                e = relative(r, y)
                assert np.isfinite(e).all()
                seedrows.append(
                    dict(
                        grid=n,
                        model=a,
                        seed=seeds[j] if a in arms else "-",
                        mean=e.mean(),
                    )
                )
                vals.append(e)
                peak.append(
                    abs(np.argmax(abs(r.sum(1)), 1) - np.argmax(abs(y.sum(1)), 1))
                )

                def power(v):
                    return abs(np.fft.rfft(v.sum(1), axis=-1))[:, 1:] ** 2

                spec.append(
                    np.linalg.norm(power(r) - power(y), axis=-1)
                    / np.linalg.norm(power(y), axis=-1)
                )
                layer.append(
                    np.linalg.norm(r - y, axis=-1) / np.linalg.norm(y, axis=-1)
                )
            err = errs[a] = np.mean(vals, 0)
            lo, hi = np.quantile(err[boot].mean(1), [0.025, 0.975])
            rows.append(
                dict(
                    grid=n,
                    model=a,
                    mean=err.mean(),
                    low=lo,
                    high=hi,
                    p95=np.quantile(err, 0.95),
                    worst=err.max(),
                    l2=np.mean(layer, axis=(0, 1))[0],
                    l5=np.mean(layer, axis=(0, 1))[1],
                    peak_ms=np.mean(peak),
                    power=np.mean(spec),
                    seconds=times[a],
                    reference=d["sim"].mean(),
                    ratio=d["sim"].mean() / times[a],
                )
            )
        for i in range(64):
            cases.append(
                dict(
                    grid=n,
                    index=i + 120,
                    spike_count_diff=int(d["mismatch"][i]),
                    **{a: e[i] for a, e in errs.items()},
                )
            )
        for a in arms:
            for b in ["Q2", "F20Scaled"]:
                delta = errs[a] - errs[b]
                lo, hi = np.quantile(delta[boot].mean(1), [0.025, 0.975])
                pairs.append(
                    dict(
                        grid=n,
                        model=a,
                        control=b,
                        delta=delta.mean(),
                        low=lo,
                        high=hi,
                        wins=int((delta < 0).sum()),
                        primary=int((n, a, b) == (320, "clock", "F20Scaled")),
                    )
                )
    for k, r in [
        ("summary", rows),
        ("paired", pairs),
        ("cases", cases),
        ("seed", seedrows),
    ]:
        write(k, r)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for a in pred:
        z = [r for r in rows if r["model"] == a]
        ax = axs[0]
        ax.plot(grids, [r["mean"] for r in z], marker="o", label=a)
        ax.fill_between(
            grids, [r["low"] for r in z], [r["high"] for r in z], alpha=0.09
        )
        axs[1].plot(
            grids,
            [r["mean"] / rows[j * 5]["mean"] for j, r in enumerate(z)],
            marker="o",
        )
    axs[0].set(
        yscale="log", ylabel="Mean aggregate relative L2", title="Absolute error"
    )
    axs[0].legend(fontsize=8, frameon=False)
    axs[1].set(
        yscale="log",
        ylabel="Error divided by Q2 error",
        title="Relative to uncorrected integration",
    )
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xticks(grids, labels=grids)
        ax.set_xlabel("Reference steps per ms")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "grid.png", dpi=180)


if __name__ == "__main__":
    main()
