from base import cfg, load, np, root, run
from train2 import model, torch

from evaluate import forecast, row, write


@torch.no_grad()
def main():
    cfg["splits"].update(delay=256, timing=256)
    a = load("delay")
    b = load("timing")
    diff = a["y"] - b["y"][:, None]
    norm = lambda x: np.mean(x * x, axis=(-1, -2))
    ref = norm(diff)
    rng = np.random.default_rng(39164)
    w = rng.multinomial(256, np.ones(256) / 256, size=10000) / 256
    for k, ms in enumerate([0.5, 1, 2, 4]):
        lo, hi = np.quantile(np.sqrt(w @ ref[:, k]), [0.025, 0.975])
        row(
            "delays",
            delay_ms=ms,
            actual_ms=a["shifts"][:, k].sum() * 0.5 / a["n"][:, k].sum(),
            rms_mV=np.sqrt(ref[:, k].mean()),
            low=lo,
            high=hi,
        )
    for arm in ["matched", "uniform"]:
        directory = run if arm == "uniform" else root / "feedback-v3"
        errors = []
        ratios = []
        for seed in cfg["seeds"]:
            preds = []
            for j in range(2):
                m = model(j, "original", seed).double()
                m.load_state_dict(
                    torch.load(
                        directory / f"models/{arm}-{j}-{seed}.pt", weights_only=True
                    )["weights"]
                )

                def predict(z):
                    return forecast(m, b["x"][:, j] + z[:, j], b["p"][:, j])

                preds.append(
                    np.stack([predict(v) for v in a["new"].transpose(1, 0, 2, 3, 4)], 1)
                    - predict(b["z"])[:, None]
                )
            v = np.stack(preds, axis=2)
            errors.append(norm(v - diff))
            ratios.append(norm(v))
        for k, ms in enumerate([0.5, 1, 2, 4]):
            res = np.sqrt(
                (w @ np.array(errors)[:, :, k].T) / (w @ ref[:, k, None])
            ).mean(1)
            lo, hi = np.quantile(res, [0.025, 0.975])

            def metric(t):
                return np.sqrt(np.mean(t, axis=1)[:, k] / ref[:, k].mean()).mean()

            row(
                "delay_effect",
                arm=arm,
                delay_ms=ms,
                relative=metric(errors),
                low=lo,
                high=hi,
                rms_ratio=metric(ratios),
            )
    write()


if __name__ == "__main__":
    main()
