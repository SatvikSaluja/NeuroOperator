from passive import *
import ctypes as ct, itertools
from scoring import score

fn = ct.CDLL(str(C / "point.so")).point
fn.argtypes = (
    [ct.c_int] * 2
    + [ct.c_double] * 6
    + [ct.c_int, np.ctypeslib.ndpointer(dtype=float, flags="C_CONTIGUOUS")]
)
fn.restype = None


def predict(model, h, a, b, t, r, param):
    z = np.empty(h)
    fn(model, h, a, b, t, r, *param, z)
    if not np.isfinite(z).all():
        raise ArithmeticError("invalid trajectory")
    return z


def active(a, y, query, rest, h):
    _, t, r = rc(a, y, h, h)
    result = {}
    rows = []
    for m, name in enumerate(["lif", "adex", "izh", "two_comp"]):
        cand = []
        for u in itertools.product([8, 12, 16, 20, 24, 28], [0.75, 1, 1.25], [0, 1]):
            train = np.stack(
                [predict(m, h, i, b, t, r, u) for i, b in zip(a, baseline(y))]
            )
            counts = [
                (len(spikes(z)) - len(spikes(v[:h]))) ** 2 for z, v in zip(train, y)
            ]
            loss = np.mean((train - y[:, :h]) ** 2) + 100 * np.mean(counts)
            cand.append((loss, u))
        loss, u = min(cand)
        rows.append(
            dict(
                model=name,
                h=h // 2,
                threshold=u[0],
                scale=u[1],
                option=u[2],
                loss=loss,
                grid_edge=int(u[0] in [8, 28] or u[1] != 1),
                trials=len(cand),
            )
        )
        result[name + "_" + str(h)] = np.stack(
            [predict(m, h, i, b, t, r, u) for i, b in zip(query, rest)]
        )
    return result, rows


if __name__ == "__main__":
    allrows = []
    for r, z in cells():
        a, y = z["a"], z["y"]
        d = r["donor"]
        f = C / f"active{d}.npz"
        log = C / f"active{d}.csv"
        if not f.exists():
            pred = {}
            rows = []
            for h in (128, 2016):
                p, l = active(a[:3], y[:3], a[-2:], baseline(y[-2:]), h)
                pred.update(p)
                rows.extend(dict(donor=d, **v) for v in l)
            write(log, rows)
            save(f, **pred)
        with log.open() as g:
            allrows.extend(list(csv.DictReader(g)))
    write(P / "active_parameters.csv", allrows)
    score("active")
