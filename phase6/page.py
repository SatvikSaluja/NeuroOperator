"""Offline viewer of predictions, with no access to any training procedure."""

import json

from base import cfg, np, root, run
from fit import restore, torch

from evaluate import compose, extra, forecast


@torch.no_grad()
def render():
    data = {}
    for name in ("gru", "tcn"):
        if name not in cfg["models"]:
            continue
        ms = [
            restore(
                (j, name, cfg["seeds"][0], cfg["width"], cfg["splits"]["train"], "all")
            )
            for j in (0, 1)
        ]
        for key in ("pair", "four"):
            d = extra(key, cfg["splits"]["pair"])
            pred, _ = compose(ms, d)
            solo = np.stack(
                [
                    forecast(ms[j % 2], d["x"][:, j], d["p"][:, j])
                    for j in range(d["y"].shape[1])
                ],
                1,
            )
            data[name + key] = [x.round(3).tolist() for x in [d["linked"], pred, solo]]
    if not data:
        return
    html = (
        (root / "viewer.html")
        .read_text()
        .replace("ARCHIVE_DATA", json.dumps(data, separators=(",", ":")))
        .replace("SEED_PLACEHOLDER", str(cfg["seeds"][0]))
    )
    (run / "index.html").write_text(html)


if __name__ == "__main__":
    render()
