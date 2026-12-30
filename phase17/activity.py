from pilot import *
from library import save
from physical import Cell

c = Cell()
c.sim.steps = 20
t = np.arange(512) * 0.5
drivers = {
    f"{a}_{name}": a * mask
    for a in [0.55, 1.1]
    for name, mask in [
        ("step", (t >= 8) & (t < 248)),
        ("repeat", (t % 64 >= 8) & (t % 64 < 56)),
    ]
}
drivers.update(
    ramp=t / 256 * 1.375, chirp=0.6875 * (1 - np.cos(2 * np.pi * 10 * (t / 256) ** 2))
)
x = np.stack(list(drivers.values()))
names = [
    s + "." + v
    for s in ["soma", "apical_trunk", "basal_1"]
    for v in [
        "Na",
        "K",
        "leak",
        "Km",
        "Ca",
        "KCa",
        "ar",
        "tauCa",
        "cm",
        "L" if s == "apical_trunk" else "Ra",
    ]
]
rows = []
for k, e in enumerate(np.eye(30)):
    f = C / f"activity-{k}.npz"
    if not f.exists():
        traces = []
        for h in [0.001, 0.0001]:
            guard()
            traces.append(
                (c.solve(0.5 + e * h / 0.3, x) - c.solve(0.5 - e * h / 0.3, x))
                / (2 * h)
            )
        save(f, J=np.stack(traces))
    for name, pair in zip(drivers, np.load(f)["J"].transpose(1, 0, 2)):
        for ms in [64, 256]:
            a, b = pair[:, : ms * 2]
            rms = lambda u: np.sqrt(np.mean(u**2))
            rows.append(
                dict(
                    coordinate=names[k],
                    protocol=name,
                    ms=ms,
                    large=rms(a),
                    small=rms(b),
                    silent=int(max(rms(a), rms(b)) < 1e-6),
                    discrepancy=rms(a - b) / max(1e-12, rms(b)),
                )
            )
write(P / "activity.csv", rows)
