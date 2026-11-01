"""Reference-step dependence and non-monotone grid effects, development only."""

import numpy as np
from resolution import source, ALREADY, GRIDS, FOUR
from stats5 import compare, waveform, write, effects, spike_trajectory


def records(n, v="base"):
    rows = []
    counts = []
    sec = []
    for i in range(128 if v == "base" else 32):
        with np.load(source(i, n, v)) as z:
            rows.append(z["y"])
            counts.append(spike_trajectory({"gids": z["gids"], "times": z["times"]})[1])
            sec.append(float(z["seconds"]))
    return np.stack(rows), np.stack(counts), sum(sec)


def main():
    arrays = {n: records(n) for n in sorted(GRIDS + ALREADY)}
    table = []
    pairs = []
    for n, (y, c, t) in arrays.items():
        for ref in [40, 80, 160]:
            if n == ref:
                continue
            z, h, _ = arrays[ref]
            stats = waveform(y, z)
            table.append(
                dict(
                    n=n,
                    ref=ref,
                    n_cases=len(y),
                    **compare(stats["rel"]),
                    seconds=t,
                    wrong_counts=(h != c).any(1).sum(),
                    upper=stats["upper"].mean(),
                    deep=stats["deep"].mean(),
                    peak=stats["latency"].mean(),
                    power=stats["power"].mean(),
                    velocity=stats["velocity"].mean(),
                )
            )
    J = {}
    for n in [20, 30, 40, 80, 160]:
        a = np.stack([records(n, v)[0] for v in FOUR], 1)
        J[n] = (a[:, ::2] - a[:, 1::2]) / 0.08
    for n in J:
        for k in [40, 80, 160]:
            if k <= n:
                continue
            for j, g in enumerate(["exc", "inh"]):
                pairs.append(
                    dict(
                        n=n,
                        ref=k,
                        gain=g,
                        **effects(J[n][:, j].sum(1), J[k][:, j].sum(1)),
                    )
                )
    write("convergence.csv", table)
    write("convergence_gain.csv", pairs)
    for row in table:
        if row["n"] in [20, 39, 40, 41, 80, 120] and row["ref"] >= row["n"]:
            print(row["n"], row["ref"], round(row["mean"], 6), row["wrong_counts"])


if __name__ == "__main__":
    main()
