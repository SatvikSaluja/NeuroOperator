import os, sys, time, numpy as np
from pathlib import Path

sys.path[:0] = ["phase11", "phase10", "phase12"]
P = Path("phase13")
C = P / "cache"


def data(t, n=8):
    with np.load(P / "synthetic.npz") as z:
        return tuple(z[k + str(t)][: 4 * n] for k in "xpy")


def features(x, p, t):
    from train import features_long, torch

    f = features_long(x, p, 128)
    tag = torch.zeros(len(x), 4, x.shape[-1])
    tag[:, t] = 1
    return torch.cat((f, tag), 1)


def model(s):
    from train import Net, torch

    m = Net("w60")
    with np.load(P / "synthetic.npz") as z:
        m.load_state_dict({k: torch.from_numpy(z[f"{s}_{k}"]) for k in m.state_dict()})
    return m.eval()


if __name__ == "__main__":
    t, b, s = map(int, sys.argv[1:])
    sys.argv = sys.argv[:1]
    x, p, y = data(t)
    if s:
        from train import torch

        torch.set_grad_enabled(False)
        m = model(s)

        def run(u, q):
            return m(features(u, q, t)).numpy() * 30 - 65

    else:
        from horizon_sim import Cell, sim

        sim.T = 128
        cells = [Cell(2 * i + t % 2, ["L2", "L5"][t // 2]) for i in range(b)]

        def run(u, q):
            return sim.solve(cells, u, q)[0]

    run(x[:b], p[:b])
    times = []
    for _ in range(3):
        start = time.perf_counter()
        v = np.vstack([run(x[i : i + b], p[i : i + b]) for i in range(0, len(x), b)])
        times.append((time.perf_counter() - start) / len(x))
    if not s:
        np.testing.assert_allclose(v, y, atol=1e-5, rtol=0)
    a = C / f"{t}-{b}-{s}.npz"
    with a.with_suffix(".tmp").open("wb") as f:
        np.savez(f, v=v, times=times)
    a.with_suffix(".tmp").replace(a)
