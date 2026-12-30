from common import *
import sys


def simulate(name, p, x, dt):
    coeff = (0.7 + 0.6 * p).T
    y = []
    if name == "heat":
        k, l, g = coeff
        m = np.arange(1, 4)[:, None]
        r = 0.08 * k * (m * np.pi) ** 2 + 0.4 * l
        b = np.exp(-r * dt / 64)
        state = np.zeros_like(r)
        u = g * (1 - b) / r * 2.0 ** (1 - m)
        for a in x.T:
            state = b * state + a * u
            y.append((state * np.sin(np.pi * m * 0.32)).sum(0))
    if name == "lv":
        a, b, c, d = coeff * np.array([[1.2], [0.8], [0.75], [1.0]])
        s = np.ones((2, len(p)))
        h = dt / 16
        for u in x.T:

            def f(z):
                v, w = z
                return np.array([v * (a - b * w) + 0.3 * u, w * (c * v - d)])

            k = f(s)
            l = f(s + h * k / 2)
            m = f(s + h * l / 2)
            s = s + h * (k + 2 * l + 2 * m + f(s + h * m)) / 6
            y.append(s[0])
    if name == "hh":
        na, pot, leak = coeff
        z = np.full(len(p), -65.0)

        def rate(x):
            return np.divide(-x, np.expm1(-x), out=np.ones_like(x), where=x != 0)

        def advance(s, a, b):
            q = a / (a + b)
            return q if s is None else q + (s - q) * np.exp(-0.025 * (a + b))

        m = n = h = None
        for u in x.T:
            for _ in range(round(dt / 0.025)):
                m = advance(m, rate((z + 40) / 10), 4 * np.exp(-(z + 65) / 18))
                h = advance(
                    h, 0.07 * np.exp(-(z + 65) / 20), 1 / (1 + np.exp(-(z + 35) / 10))
                )
                n = advance(
                    n, 0.1 * rate((z + 55) / 10), 0.125 * np.exp(-(z + 65) / 80)
                )
                A = 120 * na * m**3 * h
                B = 36 * pot * n**4
                L = 0.3 * leak
                s = A + B + L
                q = (16 * u + 50 * A - 77 * B - 54.387 * L) / s
                z = q + (z - q) * np.exp(-0.025 * s)
            y.append(z)
    y = np.stack(y, 1)
    assert np.isfinite(y).all()
    return y


def cases():
    for i in [*range(16), *range(1000, 1024), *range(2000, 2016)]:
        yield i, 0.5, 64
        if 1000 <= i < 1004:
            for t in (0.125, 0.25, 1.0):
                yield i, t, 64
            for H in (128, 256, 512, 1024):
                yield i, 0.5, H


def generate(name):
    d = dims[name]
    p, e, idx = train(d)
    f = C / f"{name}-train.npz"
    if not f.exists():
        guard()
        if name == "hnn":
            y = np.stack([np.load(C / f"hnn-train{i}.npz")["y"] for i in range(512)])
        else:
            y = simulate(
                name,
                np.stack([p, p + e, p - e], 1).reshape(-1, d),
                protocol()[idx].repeat(3, 0),
                0.5,
            ).reshape(512, 3, -1)
        save(f, y=y)
    if name == "hnn":
        return
    for dt, H in sorted(set((t, H) for i, t, H in cases())):
        guard()
        fs = [
            (i, C / f"{name}-{i}-{t}-{h}.npz")
            for i, t, h in cases()
            if t == dt and h == H and not (C / f"{name}-{i}-{t}-{h}.npz").exists()
        ]
        if not fs:
            continue
        r = []
        for i, f in fs:
            a, b = anchor(i, d)
            r.extend([a, b, *(a + 0.001 * np.eye(d)), *(a - 0.001 * np.eye(d))])
        y = simulate(
            name, np.repeat(r, 6, axis=0), np.tile(protocol(dt, H), (len(r), 1)), dt
        ).reshape(len(fs), 2 * d + 2, 6, -1)
        for (i, f), z in zip(fs, y):
            save(
                f,
                y=z[0],
                obs=z[1],
                J=((z[2 : 2 + d] - z[2 + d :]) / 0.002).transpose(1, 2, 0),
            )


if __name__ == "__main__":
    generate(sys.argv[1])
