"""Equal update budgets starting from identical isolated-cell checkpoints."""

from time import perf_counter

from base import cfg, guard, load, log, np, path, save, sys
from fit import features, models, torch
from train2 import model

arms = ["solo", "matched", "shuffled"]


def checkpoint(c, a, s):
    return models / f"{a}-{c}-{s}.pt"


def fit(seed):
    if "donor" in sys.argv:
        cfg["splits"]["donor"] = cfg["splits"]["pair"]
        d = load("donor")
        return optimize(seed, d, [("donor", d["x"], d["y"])])
    d = load("pair")
    shuffled = []
    for i in range(len(d["x"])):
        with np.load(path("shuffled", i)) as z:
            np.testing.assert_array_equal(
                z["x"], d["x"][i] + d["standard_in"][(i + 1) % len(d["x"])]
            )
            shuffled.append(z["y"])
    return optimize(
        seed,
        d,
        [
            ("solo", d["x"], d["solo"]),
            ("matched", d["x"] + d["standard_in"], d["standard"]),
            ("shuffled", d["x"] + np.roll(d["standard_in"], -1, 0), np.stack(shuffled)),
        ],
    )


def optimize(seed, d, batches):
    for c in range(2):
        for a, raw, target in batches:
            f = checkpoint(c, a, seed)
            if f.exists():
                continue
            start = perf_counter()
            m = model(c, "original", seed).train()
            opt = torch.optim.AdamW(m.parameters(), lr=0.0008)
            torch.manual_seed(seed)
            x = features(raw[:, c], d["p"][:, c])
            y = torch.tensor((target[:, c] + 65) / 30, dtype=torch.float32)
            hist = []
            for ep in range(cfg["epochs"]):
                guard()
                opt.param_groups[0]["lr"] = (
                    0.0001 + 0.0007 * (1 + np.cos(np.pi * ep / cfg["epochs"])) / 2
                )
                errors = []
                for ids in torch.randperm(len(x)).split(cfg["batch"]):
                    opt.zero_grad()
                    loss = (m(x[ids]) - y[ids]).square().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        m.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    errors.append(loss.item())
                hist.append(float(np.sqrt(np.mean(errors)) * 30))
            elapsed = perf_counter() - start
            save(
                f,
                lambda w: torch.save(
                    dict(weights=m.state_dict(), seconds=elapsed, history=hist), w
                ),
            )
            log("fit", arm=a, cell=c, seed=seed, seconds=elapsed, train_rmse=hist[-1])
            print(seed, c, a, hist[-1], flush=True)


if __name__ == "__main__":
    fit(int(sys.argv[2]))
