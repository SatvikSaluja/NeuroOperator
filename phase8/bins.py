from feedback import *

data = stack("fbbase", 12)
x, p, m = [data[k].repeat(6, 0) for k in ["x", "p", "m"]]
m = m * np.tile(gains, 12)[:, None, None]
out = []
for s in seeds:
    f = C / f"bins{s}.npz"
    if not f.exists():
        diff, start = simulate(model("frozen", s), x, p, m, 4, True)
        save(f, lambda w: np.savez_compressed(w, diff=diff, start=start))
    z = np.load(f)
    counts = np.array(
        [
            [
                [a[:, t + j : t + j + width].sum() for j in range(0, 4 * width, width)]
                for a, t in zip(z["diff"], z["start"])
            ]
            for width in [4, 8, 16]
        ]
    ).reshape(3, 12, 6, 4)
    np.testing.assert_array_equal(
        counts[1], np.load(C / f"gainbase{s}.npz")["c"].reshape(12, 6, 4)
    )
    out.append(counts)
rows = []
for width, d in zip([2, 4, 8], np.mean(out, 0)):
    r = slope(d.mean(0))
    ix = np.random.default_rng(803).integers(12, size=(2000, 12))
    samples = np.array([crossing(v) for v in slope(d[ix].mean(1))])
    for i, g in enumerate(gains):
        rows.append(
            dict(
                ms=width,
                gain=g,
                response=r[i],
                crossing=crossing(r),
                finite=np.isfinite(samples).mean(),
                low=np.nanpercentile(samples, 2.5),
                high=np.nanpercentile(samples, 97.5),
                drops=sum(np.diff(r) < 0),
            )
        )
write("bins", rows)
