from library import C, P, drives, params, guard, np, sys
from metrics import write
import csv

sys.path.insert(0, "phase14/fitting")
from physical import Cell

cell = Cell()
cell.sim.steps = 20
ids = [0, 1, 32, 129]
x = drives("hnn")[ids]
rows = []
for host, i in [("lenovo", 0), ("i3", 4), ("i5", 12)]:
    guard()
    f = C / f"portability-{i}.csv"
    if not f.exists():
        a, b = params("hnn", i)
        h = 0.001 * np.eye(10)
        ys = []
        for q in np.vstack([a, b, a + h, a - h]):
            guard()
            ys.append(cell.solve(q, x))
        y = np.stack(ys)
        J = ((y[2:12] - y[12:22]) / 0.002).transpose(1, 2, 0)
        with np.load(C / f"hnn-{i}.npz") as z:
            result = []
            for key, value, tol in [
                ("y", y[0], 1e-5),
                ("truth", y[1], 1e-5),
                ("J", J, 1e-2),
            ]:
                for k, d in zip(ids, np.abs(z[key][ids] - value)):
                    result.append(
                        dict(
                            source=host,
                            replay="lenovo",
                            profile=i,
                            stimulus=k,
                            target=key,
                            maximum=d.max(),
                            tolerance=tol,
                            passed=int(d.max() <= tol),
                        )
                    )
        write(f, result)
    with f.open() as src:
        rows.extend(list(csv.DictReader(src)))
write(P / "portability.csv", rows)
assert len(rows) == 36 and all(int(r["passed"]) for r in rows)
