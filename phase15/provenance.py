from models import *
from metrics import *
import hashlib, json, platform


def sha(f):
    with f.open("rb") as g:
        return hashlib.file_digest(g, "sha256").hexdigest()


def run():
    models_log = []
    splits = []
    for name, d in dims.items():
        p, e, idx = train(d)
        T = set(map(tuple, np.vstack([p, p + e, p - e])))
        A = {
            tuple(np.random.default_rng(160000 + i).uniform(0.2, 0.8, d))
            for i in range(64)
        }
        for tag, indices in [
            ("cal", range(16)),
            ("id", range(1000, 1024)),
            ("shift", range(2000, 2016)),
        ]:
            centers = {tuple(anchor(i, d)[0]) for i in indices}
            truth = {tuple(anchor(i, d)[1]) for i in indices}
            assert not (T | A) & (centers | truth)
            splits.append(
                dict(
                    system=name,
                    split=tag,
                    n=len(indices),
                    centers=len(centers),
                    truth=len(truth),
                    overlap=len((T | A) & (centers | truth)),
                )
            )
            T |= centers | truth
        for seed in seeds:
            for key in models + ["contrast", "joint"]:
                f = C / (
                    f"{name}-{key}-{seed}." + ("pt" if key in models else "policy")
                )
                if not f.exists():
                    continue
                z = t.load(f, weights_only=True)
                assert len(z["history"]) == 600 and np.isfinite(z["history"]).all()
                assert all(t.isfinite(v).all() for v in z["model"].values())
                models_log.append(
                    dict(
                        system=name,
                        model=key,
                        seed=seed,
                        stored_parameters=sum(v.numel() for v in z["model"].values()),
                        seconds=z["seconds"],
                        first50=np.mean(z["history"][:50]),
                        last50=np.mean(z["history"][-50:]),
                        sha256=sha(f),
                    )
                )
    write(P / "checkpoints.csv", models_log)
    write(P / "splits.csv", splits)
    print(
        len(models_log),
        "models",
        sum(z["seconds"] for z in models_log),
        "worker wall-seconds",
    )


if __name__ == "__main__":
    run()
