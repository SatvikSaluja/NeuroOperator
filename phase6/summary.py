"""Mean across initialization seeds, with no pooling across distinct cohorts."""

import csv
from collections import defaultdict
from statistics import mean

from base import cfg, run


def read(k):
    with open(run / (k + ".csv")) as f:
        return list(csv.DictReader(f))


def aggregate(rows, keys, values, out):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    with (run / (out + ".csv")).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([*keys, "seeds", *values])
        for k, a in sorted(g.items()):
            w.writerow(
                [
                    *k,
                    len(a),
                    *[
                        mean(float(z[v]) for z in a if z[v])
                        if any(z[v] for z in a)
                        else ""
                        for v in values
                    ],
                ]
            )


def main():
    sc = read("scaling")
    tags = {
        q["trial"]: q["arch"]
        for q in sc
        if q["tag"] == "all"
        and int(q["examples"]) == max(int(r["examples"]) for r in sc)
        and q["trial"].split("-")[3] == str(cfg["width"])
    }

    def main_only(k, col="trial"):
        return [dict(r, model=tags[r[col]]) for r in read(k) if r[col] in tags]

    aggregate(
        main_only("performance"),
        ["cell", "split", "model"],
        ["rmse", "f1", "mae_ms"],
        "cells_by_seed_mean",
    )
    aggregate(
        read("composition"),
        ["arch", "cells", "mode"],
        ["rmse", "f1", "mae_ms", "mean"],
        "circuit_mean",
    )
    aggregate(
        main_only("recovery", "method"),
        ["cell", "model", "observation", "gain"],
        ["mean", "sd"],
        "recovery_mean",
    )
    aggregate(
        main_only("sensitivity", "method"),
        ["cell", "model", "gain"],
        ["relative", "cosine"],
        "sensitivity_mean",
    )
    aggregate(
        main_only("scaling"),
        ["cell", "model"],
        [
            "solver_ms",
            "predict_ms",
            "train_s",
            "speed",
            "fit_break_even",
            "estimated_cold_break_even",
        ],
        "cost_mean",
    )
    aggregate(
        main_only("regime"),
        ["cell", "model", "group"],
        ["n", "rmse", "f1", "mae_ms"],
        "spike_mean",
    )


if __name__ == "__main__":
    main()
