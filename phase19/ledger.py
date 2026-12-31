"""Count explicit contrasts separately from descriptive rows and QC records."""

import pandas as pd
from pathlib import Path

p = Path("phase19")
rows = []


def add(file, n, unit, label):
    rows.append(
        dict(
            file=file,
            rows=len(pd.read_csv(p / file)),
            count=n,
            unit=unit,
            category=label,
        )
    )


for scope in ["cal", "evaluation", "replicate", "external"]:
    if not (p / f"{scope}_summary.csv").exists():
        continue
    for suf in ["summary", "seed_summary"]:
        f = f"{scope}_{suf}.csv"
        if not (p / f).exists():
            continue
        a = pd.read_csv(p / f)
        add(
            f,
            int((a.model != "fitted").sum()),
            "model/output RMSE versus RC",
            "paired rows",
        )
    for suffix in ["paired", "secondary"]:
        f = f"{scope}_{suffix}.csv"
        if (p / f).exists():
            add(
                f,
                len(pd.read_csv(p / f)),
                "metric with comparator, includes repeated endpoints",
                "paired rows",
            )
for f, k in [("averaging_summary", 5), ("alignment_summary", 8), ("rate_summary", 8)]:
    name = f + ".csv"
    a = pd.read_csv(p / name)
    add(
        name,
        int((a.method != ("single" if k == 5 else "unaligned")).sum()) * k,
        "metric versus reference",
        "paired rows",
    )
for f in [
    "repeat_summary",
    "repeat_model_summary",
    "regions_summary",
    "components_summary",
    "windows_summary",
    "evaluation_uq",
    "evaluation_risk",
    "replicate_uq",
    "replicate_risk",
    "external_uq",
    "external_risk",
    "replicate_native_summary",
    "external_native_summary",
]:
    name = f + ".csv"
    if (p / name).exists():
        add(
            name,
            len(pd.read_csv(p / name)),
            "descriptive cells across strata, arms, grids or windows",
            "descriptive",
        )
g = pd.DataFrame(rows)
g.to_csv(p / "ledger.csv", index=False)
print(g.groupby("category")["count"].sum())
