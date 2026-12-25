"""Offline rendering from versioned CSVs. No model, cache or network access."""

import csv, statistics as st, itertools, sys
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(exist_ok=True, parents=True)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def avg(rs, k):
    v = [float(r[k]) for r in rs if r.get(k)]
    return f"{st.mean(v):.5f}" if v else "—"


rows = []


def add(
    result,
    model,
    recipe,
    steps,
    test,
    n,
    source,
    rs,
    seed="11/29/67",
    status="exploratory",
    other="",
):
    rows.append(
        [
            result,
            model,
            recipe,
            str(steps),
            test,
            str(n),
            seed,
            *[avg(rs, k) for k in ("rmse", "relative", "F1", "F05")],
            other,
            status,
            source,
        ]
    )


for key, recipe, n in [
    (
        "final",
        "GRU width 60, 512 profiles, cosine",
        "128 profiles / 1536 traces / 3 templates / 4 drives",
    ),
    ("human", "16 training donors, equal donor weights", "22 donors / 145 sweeps"),
    ("within", "other sweeps diagnostic", "22 donors / 145 sweeps"),
    ("events", "L5 deposition, train-test labels", "64 profiles"),
    ("short", "sparse sweep, gain suffix", "64 schedules"),
    ("long", "sparse 1x, 512 ms in 32 ms windows, start ms", "8 schedules"),
]:
    src = "phase12/" + key + ".csv"
    for r in read(src):
        m = r["model"]
        steps = {
            "final": m.split("-")[-1],
            "events": "7200" + ("" if m.startswith("frozen") else "+300"),
            "human": "closed form" if m in ["mean", "flat"] else "300",
            "within": "300" if m == "proxy" else "closed form",
            "short": "30000+300",
            "long": "30000+300",
        }[key]
        add(
            "P12 " + key,
            m,
            recipe,
            steps,
            dict(
                final="fresh 870001–870128",
                human="human validation",
                within="human validation",
                events="64000–64063",
                short="stress-v1",
                long="stress-v1 extended",
            )[key],
            n,
            src,
            [r],
            seed="fixed" if m in ["flat", "other_sweeps", "mean"] else "11/29/67",
            status="locked test" if key == "final" else "exploratory",
        )
for src, model, info, n in [
    (
        "docs/REPORT.md",
        "FNO",
        "aggregate relative L2 .855 nominal, .452 fixed events, variance fraction .726",
        "48 ID",
    ),
    (
        "phase2/REPORT.md",
        "event vs nominal",
        "gain MAE .177 vs .208, reassignment fractions .319 and .127",
        "64 schedules",
    ),
    (
        "phase3/REPORT.md",
        "coarse to constrained",
        "graph change ratio .063, aggregate relative L2 .385 to .274",
        "64 schedules",
    ),
    (
        "phase4/REPORT.md",
        "coarse / linear / Fourier / recurrent",
        "aggregate relative L2 .331 / .260 / .214 / .212",
        "32 schedules",
    ),
]:
    add(
        "History",
        model,
        "dipole study",
        "see source",
        "historical ID",
        n,
        src,
        [],
        seed="see source",
        other=info,
    )
src = "phase5/results/forward.csv"
for r in read(src):
    if r["split"] == "final":
        add(
            "P5 dipole",
            r["method"],
            "numerical study",
            "see source",
            "final",
            r["n"],
            src,
            [],
            seed="see source",
            other="raw relative L2 " + r["mean"] + " correlation " + r["corr"],
        )
for graph in ["ring", "sparse"]:
    src = "phase12/historical.csv"
    add(
        "P6 " + graph,
        "E/I GRUs",
        "isolated + pair",
        9216,
        "wiring-v1",
        "128 schedules",
        src,
        [r for r in read(src) if r["graph"] == graph],
    )
for src in ["phase5/results/inversion.csv", "phase5/results/conformal.csv"]:
    for r in read(src):
        if r["method"] != "p54net":
            continue
        if r.get("q") == "0.9" and r["split"] == "final":
            add(
                "P5 coverage",
                "p54net",
                r["scaling"],
                "see source",
                "final",
                r["n"],
                src,
                [],
                seed="see source",
                other="nominal 90% coverage " + r["coverage"],
            )
        if r.get("sigma") == "0.001" and r["split"] == "continuous":
            add(
                "P5 inverse",
                "p54net",
                "noise .001",
                "see source",
                "continuous",
                r["n"],
                src,
                [],
                seed="see source",
                other="exc/inhib MAE " + r["a"] + " / " + r["b"],
            )
for src, k in [
    ("phase7/layer.csv", "case"),
    ("phase7/feedback.csv", "case"),
    ("phase7/drift.csv", "case"),
    ("phase8/coverage.csv", "arm"),
]:
    for r in read(src):
        add(
            src.split("/")[0],
            r[k],
            "coverage / stress",
            "see source",
            src.split("/")[1],
            r.get("n", "24"),
            src,
            [dict(r, rmse=r["mV"])],
        )


def groups(path, fields, where=lambda r: True):
    d = {}
    for r in read(path):
        if where(r):
            d.setdefault(" ".join(r[k] for k in fields.split()), []).append(r)
    return d.items()


src = "phase9/long_scores.csv"
for name, rs in groups(src, "arm", lambda r: r["drive"] == "all"):
    add(
        "P9 L5",
        "GRU",
        name,
        name.split("-")[-1],
        "long9",
        "128 profiles",
        src,
        [dict(r, rmse=r["mV"]) for r in rs],
    )
src = "phase10/matched_test.csv"
for name, rs in groups(src, "arm", lambda r: r["type"] == "-1"):
    add(
        "P10 matched",
        name,
        "41000–41511 cosine",
        7200,
        "43000–43127",
        "128 profiles / 1536 traces / 3 templates / 4 drives",
        src,
        rs,
    )
src = "phase10/horizon_scores.csv"
for name, rs in groups(src, "horizon_ms test_ms", lambda r: r["window_ms"] == "full"):
    add(
        "P10 horizon",
        "GRU",
        "train/test ms " + name,
        7200,
        "L5 horizon",
        "128 profiles",
        src,
        [dict(r, F1=r["F1_1ms"], F05=r["F1_0_5ms"]) for r in rs],
    )
src = "phase10/grid_scores.csv"
for name, rs in groups(
    src, "arm held", lambda r: r["decoder"] == "latent" and r["kHz"] == "2"
):
    add(
        "P10 pilot",
        name,
        "held label, -1 all, 4 joint",
        300,
        "grid validation",
        "24 profiles",
        src,
        [dict(r, F1=r["f1_1ms"], F05=r["f1_halfms"]) for r in rs],
    )
src = "phase11/learning_means.csv"
for r in read(src):
    if r["step"] == r["budget"]:
        h = r["arm"].startswith("h")
        add(
            "P11 horizon" if h else "P11 scaling",
            r["arm"],
            "cosine " + r["n"] + (" ms" if h else " profiles"),
            r["step"],
            "512 ms L5" if h else "42000–42063 validation",
            "64 profiles",
            src,
            [r],
        )
src = "phase11/ensemble.csv"
add(
    "P11 ensemble",
    "GRU60 x3",
    "prediction average",
    7200,
    "42000–42063 validation",
    "64 profiles",
    src,
    [read(src)[-1]],
)
for prefix, name in [
    ("", "L5 pyramidal"),
    ("type0-", "L2 pyramidal"),
    ("type1-", "L2 basket"),
]:
    src = "phase11/" + prefix + "offset.csv"
    for arm, rs in groups(src, "arm", lambda r: r["family"] == "events"):
        add(
            "P11 events",
            arm,
            "frozen wide",
            7200,
            name,
            "64 profiles",
            src,
            rs,
            seed="fixed" if arm == "solver" else "11/29/67",
        )
for src, fields, study, n in [
    ("phase11/circuits.csv", "topology feedback", "predicted feedback", "16 schedules"),
    ("phase11/resample.csv", "kHz mode", "input kHz", "16 profiles"),
    (
        "phase11/transfer.csv",
        "model trunk input_kHz output_kHz",
        "trunk, in/out kHz",
        "16 profiles",
    ),
]:
    for name, rs in groups(src, fields, lambda r: r.get("family", "all") == "all"):
        solver = name.startswith("0.")
        add(
            "P11 " + study,
            name,
            "solver" if solver else "frozen wide",
            "—" if solver else 7200,
            "62000+" if "circuits" in src else "61000+",
            n,
            src,
            rs,
            seed="fixed" if solver else "11/29/67",
        )
src = "phase11/adaptation_means.csv"
for r in read(src):
    add(
        "P11 human",
        r["arm"],
        "trace weights, " + r["n"] + " train donors",
        300,
        "human validation",
        "22 donors / 145 sweeps",
        src,
        [r],
    )
for r in read("phase12/normalized.csv"):
    add(
        "P12 normalized",
        r["model"],
        "16 donors, rest and current",
        300,
        "human validation",
        "22 donors / 145 sweeps",
        "phase12/normalized.csv",
        [r],
    )
for r in read("phase5/results/conformal.csv"):
    if (
        r["split"] == "final"
        and r["method"] == "Fvarnet"
        and r["q"] == "0.9"
        and r["scaling"] == "ensemble"
    ):
        add(
            "P5 coverage",
            "Fvarnet",
            "ensemble",
            "see source",
            "final",
            r["n"],
            "phase5/results/conformal.csv",
            [],
            seed="see source",
            other="nominal 90% coverage " + r["coverage"],
        )
for f in [
    "normalized_pairs",
    "final_seeds",
    "final_pairs",
    "events_pairs",
    "human_pairs",
    "within_pairs",
    "interaction",
    "short_pairs",
    "long_pairs",
]:
    src = "phase12/" + f + ".csv"
    for r in read(src):
        if f == "final_seeds":
            add(
                "P12 seed",
                r["model"],
                "cosine",
                r["model"].split("-")[-1],
                "fresh",
                "128 profiles",
                src,
                [r],
                seed=r["seed"],
                status="locked test",
            )
        else:
            add(
                "Paired " + f,
                r.get("left", "interaction") + " vs " + r.get("right", "control"),
                "profile or donor bootstrap",
                "see arms",
                f,
                {
                    "normalized_pairs": 22,
                    "final_pairs": 128,
                    "events_pairs": 64,
                    "human_pairs": 22,
                    "within_pairs": 22,
                    "interaction": 64,
                    "short_pairs": 64,
                    "long_pairs": 8,
                }[f],
                src,
                [],
                status="locked test" if f == "final_pairs" else "exploratory",
                other=r["metric"]
                + " change "
                + r["change"]
                + " 95% CI ["
                + r["low"]
                + ", "
                + r["high"]
                + "]",
            )
src = "phase5/results/timing.csv"
for r in read(src):
    add(
        "P5 CPU",
        r["method"],
        "paired CPU benchmark",
        "see source",
        "stock C40 comparator",
        r["n_time"] + " timing cases",
        src,
        [],
        seed="see source",
        other="stock speed " + r["stock_speed"] + " mean ms " + r["mean_ms"],
    )
src = "phase7/fitted-ci.csv"
for model in ["GLM", "LIF", "scratch", "tune"]:
    a = {r["metric"]: r["estimate"] for r in read(src) if r["method"] == model}
    add(
        "P7 Allen",
        model,
        "historical donor split",
        "see source",
        "L2/3 test",
        "8 donors",
        src,
        [dict(a, rmse=a["mV"])],
        seed="see source",
    )
src = "phase10/cold-comparison.csv"
for model in ["warm", "cold"]:
    a = {
        r["metric"]: r["value"]
        for r in read(src)
        if r["model"] == model and r["drive"] == "all"
    }
    add(
        "P10 recipe",
        model,
        "L5 cosine",
        7200,
        "long9",
        "128 profiles",
        src,
        [dict(rmse=a["mV"], relative=a["relative"], F1=a["F1_1ms"], F05=a["F1_0.5ms"])],
        seed="11",
    )
src = "phase9/grid_summary.csv"
for r in read(src):
    if float(r["cut"]) == 0 and r["hz"] in ("2000", "8000"):
        add(
            "P9 sampling",
            r["group"],
            "crossing count",
            "none",
            r["hz"] + " Hz",
            "see group",
            src,
            [],
            seed="fixed",
            other=r["sampled"] + " sampled / " + r["native"] + " native",
        )
src = "phase11/cost.csv"
for name, rs in groups(src, "batch dt"):
    add(
        "P11 timing",
        "GRU60",
        "batch and solver dt " + name,
        "7200",
        "grid pilot",
        "16 profiles",
        src,
        rs,
        other="mean speed ratio " + avg(rs, "speedup"),
    )
header = [
    "Result",
    "Model",
    "Training recipe",
    "Updates",
    "Test set",
    "Size",
    "Seeds",
    "RMSE mV",
    "Centered relative L2",
    "F1 ±1 ms",
    "F1 ±0.5 ms",
    "Other measure",
    "Status",
    "Source",
]
with (out / "CANONICAL_RESULTS.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerows([header, *rows])
with (out / "CANONICAL_RESULTS.md").open("w") as f:
    print(
        "# Canonical results\n\nDashes indicate unavailable or inapplicable measures. Each row retains its own cohort and weighting. [Reconciliation](phase12/NOTES.md).\n",
        file=f,
    )
    for row in [header, ["---"] * len(header), *rows]:
        print("| " + " | ".join(row) + " |", file=f)
