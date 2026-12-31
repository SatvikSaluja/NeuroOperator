from neural import *


def overlay(a, y, q, gated, adex):
    near = abs(a - q).argmin()
    firings = [spikes(i) for i in y]
    use = [i for i in range(3) if len(firings[i])]
    src = min(use, key=lambda i: abs(a[i] - q)) if use else None
    scheduled = np.rint(15 + (firings[near] - 15) * np.sqrt(a[near] / q)).astype(int)
    for k, events in [("overlay_near", scheduled), ("overlay_adex", spikes(adex))]:
        v = gated.copy()
        for j in events:
            if j >= len(v):
                continue
            i = j if src is None else firings[src][0]
            ref = adex if src is None else y[src]
            for h in range(-3, 4):
                if 0 <= j + h < len(v) and 0 <= i + h < len(ref):
                    w = 1 - abs(h) / 3
                    v[j + h] = (1 - w) * v[j + h] + w * ref[i + h]
        yield k, v


def run(group):
    rows = []
    for r, z in cells(group):
        a, y = z["a"], z["y"]
        d = r["donor"]
        with np.load(C / f"neural{d}.npz") as f:
            out = {
                k: f[k] for k in ["gated", "fitted", "adex", "direct", "gru", "double"]
            }
            for j in [-2, -1]:
                for m, v in overlay(
                    a[:3], y[:3, :128], a[j], f["gated"][j], f["adex"][j]
                ):
                    out.setdefault(m, np.empty((2, 128)))[j] = v
                    rows.append(
                        dict(
                            model=m,
                            donor=d,
                            sweep=r["order"][j],
                            current=a[j],
                            fit=64,
                            end=64,
                            section="within",
                            **stats(y[j, :128], v),
                        )
                    )
            save(C / f"check{d}.npz", **{k + "_128": p for k, p in out.items()})
    prefix = "overlay_" + group
    g = pd.DataFrame(rows)
    g.to_csv(P / f"{prefix}_scores.csv", index=False)
    summarize(
        g,
        pd.read_csv(P / f"neural_{group}_scores.csv").query("model=='fitted'"),
        prefix,
    )


if __name__ == "__main__":
    run(sys.argv[1])
