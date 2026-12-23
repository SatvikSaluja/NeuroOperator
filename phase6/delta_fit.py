from time import perf_counter

from base import cfg, guard, load, log, np, root, save
from feedback_train import checkpoint, features, model, torch


def get(c, arm, seed):
    m = model(c, "original", seed)
    f = (
        root / f"feedback-v3/models/matched-{c}-{seed}.pt"
        if arm == "frozen"
        else checkpoint(c, arm, seed)
    )
    m.load_state_dict(torch.load(f, weights_only=True)["weights"])
    return m


def train():
    d = load("train")
    for seed in cfg["seeds"]:
        for c in range(2):
            x = features(
                d["x"][:, :, c].reshape(-1, 3, 128), np.repeat(d["p"][:, c], 2, 0)
            ).reshape(-1, 2, 8, 128)
            y = torch.tensor((d["y"][:, :, c] + 65) / 30, dtype=torch.float32)
            for a in ["plain", "difference"]:
                f = checkpoint(c, a, seed)
                if f.exists():
                    continue
                start = perf_counter()
                m = get(c, "frozen", seed).train()
                o = torch.optim.AdamW(m.parameters(), lr=0.0006)
                torch.manual_seed(seed)
                hist = []
                for epoch in range(cfg["epochs"]):
                    guard()
                    o.param_groups[0]["lr"] = float(
                        0.0001
                        + 0.0005 * (1 + np.cos(np.pi * epoch / cfg["epochs"])) / 2
                    )
                    terms = []
                    for j in torch.randperm(len(x)).split(16):
                        o.zero_grad()
                        error = m(x[j].reshape(-1, 8, 128)).reshape(-1, 2, 128) - y[j]
                        wave = error.square().mean()
                        change = (error[:, 1] - error[:, 0]).square().mean()
                        loss = wave + int(a == "difference") * change
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            m.parameters(), 1.0, error_if_nonfinite=True
                        )
                        o.step()
                        terms.append([wave.item(), change.item()])
                    hist.append((30 * np.sqrt(np.mean(terms, 0))).tolist())
                t = perf_counter() - start
                save(
                    f,
                    lambda w: torch.save(
                        dict(weights=m.state_dict(), history=hist, seconds=t), w
                    ),
                )
                log("fit", seed=seed, cell=c, arm=a, seconds=t)
                print(seed, c, a, hist[-1], flush=True)


if __name__ == "__main__":
    train()
