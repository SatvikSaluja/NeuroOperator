from common18 import *

slot = int(sys.argv.pop())
sys.path.insert(0, "phase14/fitting")
from physical import Cell

c = Cell()
c.sim.h.dt = 0.025
c.sim.steps = 20
for r, z in list(cells())[:3]:
    d = r["donor"]
    a, y = z["a"], z["y"]
    p = np.load(C / f"hnnfit{d}.npz")["p"]
    n = y.shape[1]

    def sim(q, amps):
        guard()
        x = np.zeros((len(amps), n))
        x[:, 16:2016] = np.asarray(amps)[:, None]
        v = c.solve(0.5 + q / 0.3, x)
        return v - v[:, :15].mean(1, keepdims=True)

    if slot == 0:
        f = C / f"longpred{d}.npz"
        if not f.exists():
            save(
                f,
                **{
                    k: sim(q, a[-2:]) + y[-2:, :15].mean(1, keepdims=True)
                    for k, q in [("default", np.zeros(30)), ("fitted", p)]
                },
            )
    for k in [
        i for i in [5, 15, 25] + [j for j in range(30) if j % 10 != 5] if i % 2 == slot
    ]:
        f = C / f"long-{d}-{k}.npz"
        if f.exists():
            continue
        shift = 0.001 * np.eye(30)[k]
        cmd = [max(a[:3])]
        J = (sim(p + shift, cmd) - sim(p - shift, cmd))[0] / 0.002
        np.testing.assert_allclose(
            J[:512],
            np.load(C / f"jac-{d}-0.025-0.001-{k}.npz")["J"],
            atol=1e-5,
            rtol=1e-5,
        )
        save(f, J=J)
        print(d, k, flush=True)
