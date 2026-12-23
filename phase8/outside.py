from shared import *

D = Path("phase7/cache")
cells = list(csv.DictReader(open("phase7/cells.csv")))
layer = {
    str(r["id"]): r["layer"]
    for r in __import__("json").load(open("phase7/sources.json"))["cases"]
}
cells = [r["cell"] for r in cells if r["split"] == "test"]
ys = []
amps = []
groups = []
for c in cells:
    d = np.load(D / (c + ".npz"))
    ys.extend(d["y"])
    amps.extend(d["amp"])
    groups.extend([c] * len(d["amp"]))
y = np.stack(ys)
amps = np.array(amps)
groups = np.array(groups)
rows = []
for arm in ["frozen", "scratch", "tune"]:
    for s in [11] if arm == "frozen" else seeds:
        a = np.load(D / f"real-{arm}-{s}.npz")["a"]
        for label, ix in [
            ("nonpositive", amps <= 0),
            ("up_to_200", (amps > 0) & (amps <= 200.01)),
            ("above_200", amps > 200.01),
        ] + [
            ("layer" + l, np.array([layer[c] == l for c in groups])) for l in ["2", "3"]
        ]:
            for j in [-1, 0, 1, 2, 3]:
                if not ix.any():
                    continue
                sl = slice(None) if j < 0 else slice(32 * j, 32 * j + 32)
                vals = [
                    metrics(a[ix & (groups == c), sl], y[ix & (groups == c), sl])
                    for c in np.unique(groups[ix])
                ]
                rows.append(
                    dict(
                        arm=arm,
                        seed=s,
                        group=label,
                        start_ms="full" if j < 0 else 16 * j - 8,
                        cells=len(vals),
                        traces=ix.sum(),
                        min_pA=amps[ix].min(),
                        max_pA=amps[ix].max(),
                        mV=np.mean([v["mV"] for v in vals]),
                        relative=np.mean([v["relative"] for v in vals]),
                        observed=spikes(y)[ix, sl].sum(),
                        predicted=spikes(a)[ix, sl].sum(),
                    )
                )
write("outside", rows)
