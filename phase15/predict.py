from models import *


@t.no_grad()
def run(system):
    d = dims[system]
    for seed in seeds:
        for name in models:
            key = f"{system}-{name}-{seed}"
            f = C / f"{key}.pt"
            if not f.exists():
                continue
            m, z = fit(system, name, seed)
            for i, dt, H in cases():
                out = C / f"pred-{key}-{i}-{dt}-{H}.npz"
                if out.exists():
                    continue
                guard()
                a, _ = anchor(i, d)
                p = np.vstack([a, a + 0.001 * np.eye(d), a - 0.001 * np.eye(d)])
                start = time.perf_counter()
                # Initial information supplied numerically, predict five new protocols only.
                x = tensor(np.tile(protocol(dt, H)[1:], (len(p), 1)))
                pp = tensor(p.repeat(5, 0))
                y = t.cat([m(q, u, dt) for q, u in zip(pp.split(64), x.split(64))])
                y = (y * z["sd"] + z["mu"]).numpy().astype(float).reshape(len(p), 5, -1)
                J = ((y[1 : d + 1] - y[d + 1 :]) / 0.002).transpose(1, 2, 0)
                elapsed = time.perf_counter() - start
                assert np.isfinite(J).all()
                save(out, y=y[0], J=J, seconds=elapsed)
            print(key, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
