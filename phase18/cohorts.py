"""Combine frozen donor and sweep audit records without reading voltage arrays."""

from pathlib import Path
import json
import pandas as pd

p = Path("phase18")
rows = []
frames = []
for cohort in ("phase15", "phase16", "fresh", "shift", "historical"):
    group = cohort in {"phase15", "phase16"}
    sources = Path(cohort) / "sources.json" if group else p / f"{cohort}_sources.json"
    qc = pd.read_csv(
        p / ("sweep_quality.csv" if group else f"{cohort}_sweep_quality.csv"),
        keep_default_na=False,
    )
    if group:
        qc = qc.loc[qc.source == cohort].copy()
    qc["cohort"] = cohort
    frames.append(qc)
    for z in json.loads(sources.read_text()):
        d = z["donor"]
        a = qc.loc[qc.donor == d]
        seq = z["order"]
        eligible = z["eligible"]
        assert set(a.loc[a.eligible == 1, "sweep"]) == (set(seq) if eligible else set())
        summary = dict(
            cohort=cohort,
            donor=d,
            cell=z["cell"],
            taxon="human" if cohort == "historical" else "mouse",
            category=z.get("stratum", "5_spiny"),
            eligible=eligible,
            NWB=z.get("version"),
            url=z.get("url"),
            sha256=z.get("sha256"),
            date=z.get("utc", z.get("date")),
            sweeps=len(a),
            positive=len(seq),
            included=a.eligible.sum(),
            reason=""
            if eligible
            else z.get("error", "fewer than seven usable positive steps"),
            fit="random triples"
            if cohort == "phase15"
            else " ".join(seq[:3])
            if eligible
            else "",
            score="" if not eligible or cohort == "phase15" else " ".join(seq[-2:]),
            flags="|".join(sorted(set("|".join(a["flags"]).split("|")) - {""})),
            temperature="|".join(sorted(set(a.temperature.astype(str)))),
        )
        for key in [
            "rest",
            "variance",
            "amplitude_pA",
            "native_count",
            "response",
            "missing",
            "holding_pA",
            "drift",
        ]:
            v = pd.to_numeric(a[key], errors="coerce")
            summary[key + "_mean"] = v.mean()
            summary[key + "_defined"] = v.count()
        rows.append(summary)
summary = pd.DataFrame(rows)
assert summary.donor.is_unique and summary.cell.is_unique
summary.to_csv(p / "cohorts.csv", index=False)
sweeps = pd.concat(frames)
assert not sweeps.duplicated(["cell", "sweep"]).any()
by = summary.groupby("cohort").agg(
    enrolled=("donor", "size"),
    eligible=("eligible", "sum"),
    sweeps=("sweeps", "sum"),
    included=("included", "sum"),
)
for flag in [
    "layer_conflict",
    "count_mismatch",
    "baseline_noise",
    "invalid_step",
    "drift",
    "extreme",
]:
    by[flag + "_donors"] = (
        summary["flags"]
        .str.split("|")
        .map(lambda s: flag in s)
        .groupby(summary.cohort)
        .sum()
    )
    by[flag + "_included"] = (
        sweeps["flags"]
        .str.split("|")
        .map(lambda s: flag in s)
        .mul(sweeps.eligible)
        .groupby(sweeps.cohort)
        .sum()
    )
by.to_csv(p / "enrollment.csv")
print(by.iloc[:, :4])
