"""Average initialization replicates before resampling schedules."""

from evaluate import (
    cfg,
    ci,
    compose,
    csv,
    extra,
    forecast,
    np,
    restore,
    rmse,
    run,
    torch,
)


@torch.no_grad()
def main():
    rows = []
    cases = []
    for count, key in [(2, "pair"), (4, "four")]:
        d = extra(key, cfg["splits"]["pair"])
        for name in ["gru", "tcn"]:
            if name not in cfg["models"]:
                continue
            res = []
            for seed in cfg["seeds"]:
                ms = [
                    restore(
                        (c, name, seed, cfg["width"], cfg["splits"]["train"], "all")
                    )
                    for c in [0, 1]
                ]
                single = np.stack(
                    [
                        forecast(ms[j % 2], d["x"][:, j], d["p"][:, j])
                        for j in range(count)
                    ],
                    1,
                )
                coupled, _ = compose(ms, d)
                res.append(
                    [
                        rmse(coupled, d["linked"]).mean(1),
                        rmse(single, d["linked"]).mean(1),
                        rmse(single, d["y"]).mean(1),
                    ]
                )
            a, b, c = np.mean(res, axis=0)
            for i, (x, y, z) in enumerate(zip(a, b, c)):
                cases.append(
                    dict(
                        architecture=name,
                        cells=count,
                        schedule=i,
                        feedback=x,
                        ignore_edges=y,
                        isolated=z,
                    )
                )
            for ref, control in [("ignore_edges", b), ("isolated", c)]:
                rows.append(
                    dict(
                        architecture=name,
                        cells=count,
                        control=ref,
                        n=len(a),
                        wins=int((a < control).sum()),
                        **ci(a - control),
                    )
                )
    for k, items in [("circuit_paired", rows), ("circuit_cases", cases)]:
        if not items:
            continue
        with (run / (k + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=items[0], lineterminator="\n")
            w.writeheader()
            w.writerows(items)


if __name__ == "__main__":
    main()
