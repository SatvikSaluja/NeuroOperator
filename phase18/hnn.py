from common18 import *
import itertools

slot = int(sys.argv.pop())
sys.path.insert(0, "phase14/fitting")
from physical import Cell

c = Cell()


def run(r, z):
    d = r["donor"]
    a, y = z["a"], z["y"]
    base = y[:, :15].mean(1)
    grid = [-0.1, 0, 0.1]
    c.sim.h.dt = 0.025
    c.sim.steps = 20

    def sim(p, amps, n):
        guard()
        x = np.zeros((len(amps), n))
        x[:, 16:] = np.asarray(amps)[:, None]
        v = c.solve(0.5 + p / 0.3, x)
        return v - v[:, :15].mean(1, keepdims=True)

    def loss(q, active):
        v = sim(q, a[:3], 128) + base[:3, None]
        target = y[:3, :128]
        subset = target.max(1) < 0
        if active or not subset.any():
            subset[:] = True
        e = np.mean((v[subset] - target[subset]) ** 2)
        if active:
            e += 100 * np.mean(
                [(len(spikes(w)) - len(spikes(t))) ** 2 for w, t in zip(v, target)]
            )
        return float(e)

    fit = C / f"hnnfit{d}.npz"
    if not fit.exists():
        p = np.zeros(30)
        logs = []
        for stage in [0, 1]:
            trials = []
            for u, v in itertools.product(grid, repeat=2):
                q = p.copy()
                if stage:
                    q[:2] = u, v
                else:
                    q[2::10] = u
                    q[8::10] = v
                value = loss(q, stage)
                logs.append(dict(donor=d, stage=stage, u=u, v=v, loss=value))
                trials.append((value, q))
            p = min(trials, key=lambda l: l[0])[1]
        write(P / f"hnn_grid_{d}.csv", logs)
        save(fit, p=p)
    p = np.load(fit)["p"]
    amp = [a[:3].max()]
    for name, q in [("default", np.zeros(30)), ("fitted", p)]:
        f = C / f"hnn{name}{d}.npz"
        if not f.exists():
            save(f, pred=sim(q, a[-2:], 512) + base[-2:, None])
    for dt in [0.025, 0.0125]:
        c.sim.h.dt = dt
        c.sim.steps = round(0.5 / dt)
        for h in [0.001, 0.0001]:
            for k, e in enumerate(np.eye(30)):
                f = C / f"jac-{d}-{dt}-{h}-{k}.npz"
                if not f.exists():
                    save(
                        f,
                        J=(sim(p + h * e, amp, 512)[0] - sim(p - h * e, amp, 512)[0])
                        / (2 * h),
                    )
            print(d, dt, h, flush=True)


for r, z in list(cells())[:3][slot::2]:
    run(r, z)
