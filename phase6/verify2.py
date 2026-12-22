"""Recompute grouped metrics from stored predictions and check cache integrity."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path(__file__).parent


def read(name):
    with (d / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def agree(a, b):
    np.testing.assert_allclose(float(a), float(b), rtol=1e-6, atol=1e-6)


for f in ["morph", "rings", "config2"]:
    conf = root / (f + ".json")
    c = json.loads(conf.read_text())
    d = root / c["id"]
    keys = {f"n{n}": 64 for n in c.get("sizes", [])} or c["splits"]
    seen = set()
    files = [conf]
    for k, n in keys.items():
        for i in range(n):
            path = d / "data" / f"{k}-{i:04}.npz"
            files.append(path)
            with np.load(path) as data:
                assert all(np.isfinite(t).all() for t in data.values())
                if f == "morph":
                    identity = tuple(data["scale"])
                    assert identity not in seen
                    seen.add(identity)
                if f == "config2" and k != "four":
                    identity = data["p"].tobytes()
                    assert identity not in seen
                    seen.add(identity)
    files += sorted((d / "models").glob("*.pt"))
    if f == "morph":
        for row in read("summary"):
            vals = [
                float(r["rmse"])
                for r in read("cell")
                if r["arm"] == row["arm"] and r["split"] == row["split"]
            ]
            assert len(vals) == int(row["n"])
            agree(np.mean(vals), row["rmse"])
    elif f == "rings":
        for row in read("ring_summary"):
            vals = [
                float(r["rmse"])
                for r in read("ring_seed")
                if r["mode"] == "online"
                and r["size"] == row["size"]
                and r["protocol"] == row["protocol"]
            ]
            assert len(vals) == 3
            agree(np.mean(vals), row["online"])
            agree(float(row["online"]) - float(row["oracle"]), row["mean"])
    else:
        for arm in ["original", "random", "target", "random_spike", "target_spike"]:
            for k in ["pair", "four", "near"]:
                vals = []
                for seed in c["seeds"]:
                    file = d / "models" / f"forecast-{arm}-{seed}.npz"
                    if k == "pair":
                        files.append(file)
                    with np.load(file) as z:
                        vals.append(
                            np.linalg.norm(z[k] - z[k + "_truth"], axis=-1).mean(1)
                            / np.sqrt(128)
                        )
                a = [
                    float(r["near_mv" if k == "near" else k])
                    for r in read("cases")
                    if r["arm"] == arm
                ]
                np.testing.assert_allclose(a, np.mean(vals, 0))
    (d / "cache.sha256").write_text(
        "".join(
            hashlib.sha256(p.read_bytes()).hexdigest()
            + "  "
            + str(p.relative_to(root))
            + "\n"
            for p in files
        )
    )
    print(c["id"], len(files), "verified")
