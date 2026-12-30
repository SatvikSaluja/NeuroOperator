from library import *
from metrics import write
from intervals import ci


def table(n):
    scores = []
    pairs = []
    for i in range(384):
        guard()
        F = np.load(C / f"{n}-{i}.npz")["F"]
        B, V = basis(F)
        Q = V.T @ F[1:129] @ V
        H = V.T @ B @ V
        scores.append(ld(H + Q) - ld(H))
        l, r = np.triu_indices(128, 1)
        pairs.append(ld(H + Q[l] + Q[r]) - ld(H))
    out = []
    for k in [32, 64, 128]:
        for size, z in [(1, np.array(scores)[:, :k]), (2, np.array(pairs)[:, r < k])]:
            fixed = z[:64].mean(0).argmax()
            idx = (
                np.array([fixed])
                if size == 1
                else np.array([l[r < k][fixed], r[r < k][fixed]])
            )
            for tag, group in [("dev", z[:64]), ("id", z[192:320]), ("shift", z[320:])]:
                delta = group.max(1) - group[:, fixed]
                m, lo, hi = ci(delta)
                out.append(
                    dict(
                        system=n,
                        k=k,
                        size=size,
                        split=tag,
                        n=len(group),
                        fixed=" ".join(map(str, idx + 1)),
                        fixed_score=group[:, fixed].mean(),
                        random_exact=group.mean(),
                        oracle=group.max(1).mean(),
                        delta=m,
                        lo=lo,
                        hi=hi,
                    )
                )
    write(P / f"ceiling-{n}.csv", out)


if __name__ == "__main__":
    table(sys.argv[1])
