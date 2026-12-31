from neural import *
import ctypes as ct, itertools
from scipy.optimize import least_squares

call = ct.CDLL(str(C / "hh.so")).hh
call.argtypes = [ct.c_double] * 3 + [
    np.ctypeslib.ndpointer(dtype=float, flags="C_CONTIGUOUS")
]
call.restype = None


def fit_hh(a, y, q, b, refine=True):
    R = rc(a, y, 128, 128)[2]

    def run(u, i, rests):
        p = np.empty((len(i), 128))
        for j, amp in enumerate(i):
            call(amp * R * u[0], u[1], u[2], p[j])
        return p - p[:, :15].mean(1, keepdims=True) + rests[:, None]

    def err(u, prior=False):
        delta = (run(u, a, baseline(y)) - y[:, :128]).ravel()
        return np.r_[delta, (u - 1) / 0.1] if prior else delta

    def loss(u):
        p = run(u, a, baseline(y))
        return np.mean((p - y[:, :128]) ** 2) + 100 * np.mean(
            [(len(spikes(x)) - len(spikes(t[:128]))) ** 2 for x, t in zip(p, y)]
        )

    start = min(
        itertools.product([0.25, 0.5, 1, 2], [0.8, 1, 1.2], [0.8, 1, 1.2]), key=loss
    )
    out = {"hh": run(start, q, b)}
    pars = []
    if refine:
        low = np.array([0.25, 0.8, 0.8])
        high = np.array([2, 1.2, 1.2])
        for m in ["hh", "trf", "map"]:
            u = np.array(start)
            calls = 36
            status = 1
            if m != "hh":
                res = least_squares(
                    err,
                    u,
                    args=(m == "map",),
                    bounds=(low, high),
                    max_nfev=15,
                    method="trf",
                )
                u = res.x
                calls = res.nfev
                status = res.status
                out[m] = run(u, q, b)
            pars.append(
                dict(
                    model=m,
                    scale=u[0],
                    Na=u[1],
                    K=u[2],
                    edge=np.isclose(u, low).sum() + np.isclose(u, high).sum(),
                    loss=loss(u),
                    status=status,
                    nfev=calls,
                )
            )
    return out, pars


def run():
    logs = []
    rows = []
    for r, z in cells():
        a, y = z["a"], z["y"]
        d = r["donor"]
        b = baseline(y[-2:])
        path = C / f"hh{d}.npz"
        report = C / f"hh{d}.csv"
        if not path.exists():
            out, pars = fit_hh(a[:3], y[:3], a[-2:], b)
            write(report, [dict(donor=d, **p) for p in pars])
            save(path, **out)
        with open(report) as f:
            logs.extend(csv.DictReader(f))
        with np.load(path) as f:
            for m, p in f.items():
                for j in [-2, -1]:
                    rows.append(
                        dict(
                            model=m,
                            donor=d,
                            sweep=r["order"][j],
                            fit=64,
                            end=64,
                            section="within",
                            **stats(y[j, :128], p[j]),
                        )
                    )
    write(P / "hh_parameters.csv", logs)
    write(P / "hh_scores.csv", rows)
    summarize(
        pd.DataFrame(rows),
        pd.read_csv(P / "passive_scores.csv").query("model=='fitted'"),
        "hh",
    )


if __name__ == "__main__":
    run()
