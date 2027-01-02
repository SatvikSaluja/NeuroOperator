"""Cross-check published denominators, decisions, intervals and resource costs."""

import hashlib
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
from directional import Net
from settings import ROOT, RESULTS


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def close(first, second):
    np.testing.assert_allclose(first, second, rtol=1e-8, atol=1e-10)


def verify():
    table = read("posterior")
    assert not table.duplicated(["model", "drive", "sigma"]).any()
    assert len(table) == 56
    for (model, sigma), block in table.groupby(["model", "sigma"]):
        block = block.set_index("drive")
        assert set(block.index) == {"all", "7", "11", "15"}
        groups = block.drop("all")
        assert groups.n.sum() == block.loc["all", "n"] == 10000
        for metric in [
            "mae",
            "mse",
            "median_mae",
            "median_mse",
            "coverage",
            "content",
            "nll",
        ]:
            close(
                np.average(groups[metric], weights=groups.n), block.loc["all", metric]
            )
    paired = read("paired")
    assert (
        len(paired) == 40 and not paired.duplicated(["drive", "sigma", "metric"]).any()
    )
    for row in paired.itertuples():
        sub = table[(table.drive == row.drive) & (table.sigma == row.sigma)].set_index(
            "model"
        )
        close(
            row.mean_delta, sub.loc["A10", row.metric] - sub.loc["sparse", row.metric]
        )
        assert row.low <= row.mean_delta <= row.high
    grid = read("grid")
    assert (
        len(grid) == 294
        and not grid.duplicated(["drive", "model", "sodium", "potassium"]).any()
    )
    assert (grid.coverage_high > grid.coverage_low).all()
    for (model, drive), group in grid.groupby(["model", "drive"]):
        arm = table[
            (table.drive == str(drive)) & (table.sigma == 3) & (table.model == model)
        ].iloc[0]
        assert len(group) == 49 and group.n.sum() == arm.n
        for metric in ["coverage", "mae"]:
            close(np.average(group[metric], weights=group.n), arm[metric])
    costs = read("latency_summary").set_index(["arm", "batch"])
    for key, group in read("latency").query("cold==False").groupby(["arm", "batch"]):
        assert len(group) == 5
        close(group.ms_per_trace.median(), costs.loc[key, "ms_per_trace"])
    for model, group in read("training").groupby("model"):
        count = sum(p.numel() for p in Net(model, 73).parameters())
        assert group.seed.nunique() == 5 and (group.params == count).all()
        print(
            model, count, "parameters, peak RSS MiB", round(group.peak.max() / 1024, 1)
        )
    tests = read("primary").query("group=='5_aspiny'")
    assert len(tests) == 6 and (tests.donors == 19).all()
    assert (tests.wins + tests.losses + tests.ties == tests.donors).all()
    assert (tests.passed == (tests.family_hi < tests.limit)).all()
    for row in read("sampling").query("group=='5_aspiny'").itertuples():
        assert (row.donors, row.queries) == (19, 291)
        close(row.retention, row.retained63 / row.reference63)
        close(row.recall, row.matched / row.peaks)
    assert read("order_check").queries.sum() == 0
    with zipfile.ZipFile(ROOT / "review/blind.zip") as kit:
        for line in kit.read("SHA256SUMS").decode().splitlines():
            sha, path = line.split()
            assert hashlib.sha256(kit.read(path)).hexdigest() == sha
        for name in ["QUESTIONS.md", "FORM.md"]:
            assert (
                kit.read("independent_validation/review/" + name)
                == (ROOT / "review" / name).read_bytes()
            )
    print("Published table and review package checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify()
