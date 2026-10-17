"""Inspect training bottlenecks without consulting any post-selection outcomes."""

import csv
import json
import numpy as np
import torch
from common import LOG, atomic, path
from cells import features
from contrast import read, net
from hybrid import record
from residuals import profile


def conditional(records):
    groups = {}
    for k in ["mismatch", "matched", "quiet", "fastest"]:
        if k in ["quiet", "fastest"]:
            a = (
                [r for r in records if r["peak_mv_error"] < 0.5]
                if k == "quiet"
                else [r for r in records if r["peak_mv_error"] >= 10]
            )
        else:
            a = [r for r in records if (r["spikes"] > 0) == (k == "mismatch")]
        if a:
            groups[k] = dict(
                n=len(a),
                rel=np.mean([r["rel"] for r in a]),
                fraction=sum(r["energy"] for r in a)
                / sum(r["energy"] for r in records),
            )
    return groups


@torch.no_grad()
def main():
    items = [
        ("hnn", lambda i: path("val", i, 20), "local-full-1-11-2048-3200"),
        (
            "event",
            lambda i: record("val", i, 20, "deliver3"),
            "refined-20-2048-9600-11",
        ),
    ]
    results = []
    metrics = {}
    for label, fn, model in items:
        m = net(read(model))
        all_q = []
        all_y = []
        all_p = []
        rows = []
        for i in range(128):
            with np.load(fn(i)) as z, np.load(path("val", i, 40)) as t:
                x = torch.from_numpy(features(z, 20)[None])
                g = torch.tensor((z["p"][:2] - 1) / 0.4, dtype=torch.float32)[None]
                q = m(x, g)[0].numpy()
                a = q.sum(1)
                y = t["y"]
                delta = q - t["cell"][:, :, ::5]
                all_p.append(z["p"])
                all_y.append(y)
                all_q.append(a)
                u = lambda r: np.bincount(r["gids"], minlength=24)[:24]
                spike_count = np.abs(u(z) - u(t))
                # These voltage-only diagnostics are retrospective, never predictor features.
                volt_error = np.abs(z["volt"] - t["volt"])
                rel = np.linalg.norm((a - y).sum(0)) / np.linalg.norm(y.sum(0))
                pre = delta.sum((0, 1))[:40]
                post = delta.sum((0, 1))[40:]
                energy = np.sum((a - y).sum(0) ** 2)
                rows.append(
                    dict(
                        method=label,
                        i=i,
                        rel=rel,
                        energy=energy,
                        spikes=spike_count.sum(),
                        peak_mv_error=volt_error.max(),
                        early=(pre @ pre).item(),
                        late=(post @ post).item(),
                        L2=np.linalg.norm(a[0] - y[0]),
                        L5=np.linalg.norm(a[1] - y[1]),
                    )
                )
        metrics[label] = dict(
            groups=conditional(rows),
            profile=profile(np.array(all_q), np.array(all_y), np.array(all_p)),
        )
        results.extend(rows)
    atomic(LOG / "residual_validation.json", metrics)
    with (LOG / "case_errors.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    print(json.dumps({k: v["groups"] for k, v in metrics.items()}, indent=1))


if __name__ == "__main__":
    main()
