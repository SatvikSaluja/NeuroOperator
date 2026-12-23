"""Recompute disconnected control and normalized errors from saved wiring predictions."""

from base import load, np, run, cfg, root
from evaluate import forecast, row, write
from train2 import model, torch


@torch.no_grad()
def main():
    d = load("pair")
    for s in cfg["seeds"]:
        free = np.empty_like(d["ring"])
        for j in range(2):
            m = model(j, "original", s).double()
            m.load_state_dict(
                torch.load(root / f"long-v2/models/{j}-{s}-9216.pt", weights_only=True)[
                    "weights"
                ]
            )
            free[:, j::2] = forecast(
                m, d["x"][:, j::2].reshape(-1, 3, 128), d["p"][:, j::2].reshape(-1, 4)
            ).reshape(-1, 8, 128)
        with np.load(run / f"models/9216-{s}-ignore.npz") as f:
            np.testing.assert_allclose(free, f["pred"], atol=1e-6)
        for name in ["ring", "rewired", "sparse", "full"]:
            y = d[name]
            with np.load(run / f"models/9216-{s}-{name}.npz") as f:
                for tag, a in [("online", f["pred"]), ("disconnected", free)]:
                    center = lambda x: x - x.mean(-1, keepdims=True)
                    e = a - y
                    rms = lambda x: np.sqrt(np.mean(x**2, -1)).mean()
                    row(
                        "offsets",
                        seed=s,
                        graph=name,
                        mode=tag,
                        rmse=rms(e),
                        centered_rmse=rms(center(e)),
                        relative=np.linalg.norm(e) / np.linalg.norm(y),
                        rest_relative=np.linalg.norm(e) / np.linalg.norm(y + 65),
                        centered_relative=np.linalg.norm(center(e))
                        / np.linalg.norm(center(y)),
                    )
    write()


if __name__ == "__main__":
    main()
