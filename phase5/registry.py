"""Export completed and unfinished trials, without inferring success from a file name."""

import csv
import gzip
import io
import json
import shutil
from collections import Counter

import torch
from common import LOG, MODELS, atomic
from protocol import RESULT, sha
from stats5 import write


def compress(path, target):
    temp = target.with_suffix(".tmp")
    with (
        path.open("rb") as f,
        temp.open("wb") as w,
        gzip.GzipFile(fileobj=w, mode="wb", mtime=0) as g,
    ):
        shutil.copyfileobj(f, g)
    temp.replace(target)


def main():
    records = []
    configs = {}
    histories = []
    for path in sorted(MODELS.glob("*.pt")):
        st = torch.load(path, weights_only=True, map_location="cpu")
        cfg = st.get("cfg", st.get("config"))
        if cfg is None:
            raise ValueError(path)
        best = st["best"]
        f = path.stem
        configs[f] = cfg
        for row in st["history"]:
            histories.append({"trial": f, **row})
        assert st["step"] == st["history"][-1]["step"]
        records.append(
            {
                "trial": f,
                "seed": cfg.get("seed"),
                "examples": cfg.get("count", cfg.get("train")),
                "split": cfg.get("split", "train"),
                "updates": st["step"],
                "max_updates": cfg.get("steps", cfg.get("maxstep")),
                "seconds": st["seconds"],
                "best_update": best["step"],
                "rel": best["rel"],
                "L2": best["upper"],
                "L5": best["deep"],
                "peak": best["peak"],
                "latency": best["latency"],
                "power": best["power"],
                "parameters": st.get("params", ""),
                "hash": sha(path),
            }
        )
    write("trials.csv", records)
    atomic(RESULT / "trial_specs.json", configs)
    keys = ["trial", "step"] + sorted(
        set().union(*(r.keys() for r in histories)) - {"trial", "step"}
    )
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    w.writerows(histories)
    (RESULT / "histories.csv.gz").write_bytes(
        gzip.compress(buf.getvalue().encode(), mtime=0)
    )
    events = Counter()
    for line in (LOG / "EXPERIMENT_LEDGER.jsonl").read_text().splitlines():
        events[json.loads(line)["kind"]] += 1
    costs = Counter()
    count = Counter()
    with (LOG / "records.tsv").open() as f:
        for s, i, n, v, sec, _, _, _ in csv.reader(f, delimiter="\t"):
            group = f"{s}_{n}_{v}"
            costs[group] += float(sec)
            count[group] += 1
    assert sum(count.values()) == 38624
    write(
        "simulation_costs.csv",
        [
            {
                "group": k,
                "records": count[k],
                "worker_s": c,
                "per_record_s": c / count[k],
            }
            for k, c in sorted(costs.items())
        ],
    )
    summary = {
        "trials": len(records),
        "wall_seconds_sum": sum(r["seconds"] for r in records),
        "primary_hnn_seconds_sum": sum(costs.values()),
        "events": events,
        "checkpoints": sum(r["updates"] == r["max_updates"] for r in records),
    }
    atomic(RESULT / "ledger_counts.json", summary)
    for f in (
        "records.tsv",
        "EXPERIMENT_LEDGER.jsonl",
        "grid.csv",
        "adaptive.csv",
        "policy_curve.csv",
        "case_errors.csv",
        "packed.csv",
        "mesh.csv",
        "local.csv",
        "swift.csv",
    ):
        compress(LOG / f, RESULT / (f + ".gz"))
    for f in (
        "RESULTS_SUMMARY.csv",
        "BEST_MODELS.json",
        "verified_store.json",
        "accelerated.json",
        "residual_validation.json",
        "simulation.json",
        "transport_decision.json",
        "fitted2_choice.json",
        "fitted4_choice.json",
        "policy_stage3.json",
        "resolution_pilot_group.json",
    ):
        shutil.copyfile(LOG / f, RESULT / f)
    print(
        len(records),
        round(summary["wall_seconds_sum"]),
        round(summary["primary_hnn_seconds_sum"]),
        len(histories),
    )


if __name__ == "__main__":
    main()
