from uncertain import *


def readlib(scope):
    lib = []
    for r in json.load(open(P / f"{scope}_manifest.json")):
        if not r["eligible"]:
            continue
        with np.load(C / (r["subject"] + ".npz")) as q:
            lib.append(
                (
                    dict(
                        r,
                        donor=r["subject"],
                        group="external",
                        kind=r.get("did", "001281"),
                    ),
                    dict(q),
                )
            )
    assert len(set(r["donor"] for r, z in lib)) == len(lib)
    return lib


def native(scope, lib):
    g = pd.read_csv(P / f"{scope}_qc.csv").set_index(["subject", "sweep"])
    x, y, b = inputs(lib)
    base, gated, adex = controls(lib)
    ps, (prob, cnt, mass, _), *_ = predict(JOBS[5], x, b)
    out = []
    for i, (r, z) in enumerate(lib):
        for j in [-2, -1]:
            k = 2 * i + j + 2
            s = r["order"][j]
            d = r["donor"]
            truth = np.array(json.loads(g.loc[(d, s), "native_times"]))
            times = decode(prob[k], cnt[k], mass[k])
            v = ps[:, k].mean(0)
            q = hybrid(v, times, z["a"][j], z["a"][:3], z["y"][:3], adex[k])
            for m, p in [
                ("RC", base[k]),
                ("gated", gated[k]),
                ("AdEx", adex[k]),
                ("multi", v),
                ("hybrid", q),
            ]:
                e = spikes(p) * 0.5
                cols = {
                    f"f{tol}": division(2 * match(truth, e, tol), len(e) + len(truth))
                    for tol in [0.5, 1, 2, 5]
                }
                out.append(
                    dict(
                        donor=d,
                        sweep=s,
                        model=m,
                        native=len(truth),
                        binned=len(spikes(y[k])),
                        pred=len(e),
                        **cols,
                    )
                )
    write(P / f"{scope}_native.csv", out)


if __name__ == "__main__":
    scope = sys.argv[1]
    lib = readlib(scope)
    assert all(r["role"] == scope for r, z in lib)
    print(scope, len(lib), "eligible", flush=True)
    evaluate(lib, scope)
    paired(scope)
    intervals(scope)
    native(scope, lib)
