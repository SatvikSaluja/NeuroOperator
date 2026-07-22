import time

import numpy as np
import torch
from eval2 import configs, seeds
from events import events
from study import ck, encode, read, restore, root


@torch.no_grad()
def main():
    files = list((root / "sim").glob("*.npz"))
    times = []
    for f in files:
        with np.load(f) as v:
            times.append(
                [
                    float(v["seconds"]),
                    float(v["pre"]) if "pre" in v else np.nan,
                    int(v["rss"]),
                ]
            )
    times = np.array(times)
    print(
        "new cases, sum worker sec, medians, peak KiB",
        len(files),
        times[:, 0].sum(),
        np.nanmedian(times, 0),
        times[:, 2].max(),
    )
    p = read("test", 32)[0]
    e = np.array([events(v) for v in p])
    for task, name in configs.items():
        members = [restore(name, s) for s in seeds]
        for n in (1, 32):
            for mode in (
                ["timestamp", "reconstruct"] if task in ("B", "H") else ["nominal"]
            ):
                trials = []
                for _ in range(35 if mode != "reconstruct" else 12):
                    start = time.perf_counter()
                    x = encode(
                        p[:n],
                        name.split("-")[1],
                        80,
                        e[:n] if mode == "timestamp" else None,
                    )
                    _y = sum(m(x).numpy() * s for m, s in members).sum(1) / 3
                    trials.append((time.perf_counter() - start) / n)
                print(task, n, mode, "ms", 1000 * np.median(trials[2:]))
    values = [torch.load(f, weights_only=True)["info"] for f in ck.glob("*.pt")]
    print(
        "fits, seconds, peak KiB",
        len(values),
        sum(v["seconds"] for v in values),
        max(v["rss"] for v in values),
    )
    for k, v in configs.items():
        print(
            k, "training seconds", sum(a["seconds"] for a in values if a["config"] == v)
        )


if __name__ == "__main__":
    main()
