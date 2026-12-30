from pathlib import Path
import numpy as np, os, time

P = Path("phase15")
C = P / "cache"
C.mkdir(exist_ok=True)
dims = {"lv": 4, "heat": 3, "hh": 3, "hnn": 10}
seeds = [11, 29, 67]


def guard():
    if time.time() >= 1800316800 or (P / "STOP").exists():
        raise SystemExit(75)
    for b in Path("/sys/class/power_supply").glob("BAT*/capacity"):
        if (
            int(b.read_text()) <= 50
            and (b.parent / "status").read_text().strip() == "Discharging"
        ):
            raise SystemExit(75)


def save(f, **kw):
    tmp = f.with_suffix(".tmp")
    with tmp.open("wb") as g:
        np.savez_compressed(g, **kw)
    tmp.replace(f)


def protocol(dt=0.5, H=64):
    t = np.arange(round(H / dt)) * dt % 64
    return ((t >= 8) & (t < 56)) * np.vstack(
        [np.full_like(t, a) for a in [0.55, 0.275, 0.825, 1.1, 1.375]]
        + [1.375 * (t - 8) / 48]
    )


def anchor(i, d):
    r = np.random.default_rng(153000 + i)
    p = r.uniform(0.2, 0.8, d) if i < 2000 else r.choice([0.06, 0.94], d)
    return p, p + r.uniform(-0.025, 0.025, d)


def train(d):
    r = np.random.default_rng(152000)
    p = r.uniform(0.15, 0.85, (512, d))
    idx = r.integers(6, size=len(p))
    e = np.eye(d)[r.integers(d, size=len(p))] * 0.005
    return p, e, idx
