import sys, os, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "phase15")
from systems import simulate, protocol, dims, save

P = Path("phase16")
C = P / "cache"
C.mkdir(exist_ok=True)


def guard():
    if time.time() >= 1800316800 or (P / "STOP").exists():
        raise SystemExit(75)
    for b in Path("/sys/class/power_supply").glob("BAT*/capacity"):
        if (
            int(b.read_text()) <= 50
            and (b.parent / "status").read_text().strip() == "Discharging"
        ):
            raise SystemExit(75)


def params(n, i):
    r = np.random.default_rng(16000000 + i)
    d = dims[n]
    a = (
        r.uniform(0.2, 0.8, d)
        if i < 320
        else r.uniform(0.04, 0.14, d) + r.integers(2, size=d) * 0.82
    )
    return a, a + r.uniform(-0.025, 0.025, d)


def drives(n):
    t = np.arange(128) / 128
    r = np.random.default_rng(1601 + list(dims).index(n))
    x = [protocol()[0]]
    for j in range(128):
        s = r.uniform(0.02, 0.28)
        l = r.uniform(0.28, 0.7)
        q = (t - s) / l
        k = r.uniform(1, 6)
        v = [
            1 + 0 * q,
            q,
            1 - q,
            0.5 + 0.5 * np.cos(2 * np.pi * q * k),
            (q * k % 1 < 0.35),
            np.exp(-(((q - 0.5) * 5) ** 2)),
            np.abs(2 * q - 1),
            r.random(8).repeat(16),
        ][j % 8]
        if n in ("lv", "heat"):
            v = v * (1 + 0.35 * np.cos(2 * np.pi * t * k))
        if n == "hh":
            v = v - 0.12
        x.append(np.where((q >= 0) & (q < 1), v * r.uniform(0.24, 1.45), 0))
    x.append(0.6 * (1 + np.sin(18 * t * t)))
    assert len(np.unique(x, axis=0)) == 130
    return np.stack(x)


def noise(n):
    return 1 if n in ["hh", "hnn"] else 0.02


def info(n, J):
    return J.swapaxes(-1, -2) @ J / noise(n) ** 2


def basis(F):
    d = F.shape[-1]
    B = F[0] + 1600 * np.eye(d)
    return B, np.linalg.eigh(B)[1][:, : d // 2]


def ld(M):
    return np.linalg.slogdet(M)[1]


def gain(B, V, F):
    return ld(V.T @ (B + F) @ V) - ld(V.T @ B @ V)


def generate(n, i):
    f = C / f"{n}-{i}.npz"
    if f.exists():
        return
    guard()
    a, b = params(n, i)
    d = len(a)
    x = drives(n)
    e = 0.001 * np.eye(d)
    q = np.vstack([a, b, a + e, a - e])
    if n == "hnn":
        from physical import Cell

        if not hasattr(generate, "c"):
            generate.c = Cell()
        c = generate.c
        c.sim.steps = 20
        ys = []
        for j, p in enumerate(q):
            part = C / f"part{i}-{j}.npz"
            if not part.exists():
                guard()
                save(part, y=c.solve(p, x))
            ys.append(np.load(part)["y"])
        y = np.stack(ys)
    else:
        y = simulate(n, q.repeat(130, 0), np.tile(x, (len(q), 1)), 0.5).reshape(
            len(q), 130, 128
        )
    assert np.isfinite(y).all()
    J = ((y[2 : 2 + d] - y[2 + d :]) / 0.002).transpose(1, 2, 0)
    save(f, y=y[0], truth=y[1], J=J, F=info(n, J))
    print(f, flush=True)


if __name__ == "__main__":
    n = sys.argv[1]
    start, step, limit = map(int, sys.argv[2:])
    del sys.argv[1:]
    sys.path.insert(0, "phase14/fitting")
    for i in range(start, limit, step):
        generate(n, i)
