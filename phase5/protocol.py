"""Prespecified catalogue and immutable artefact identities, independent of final outcomes."""

import hashlib, json
from common import ROOT, MODELS, LOG
from plan import load

SEEDS = [11, 29, 67]
SETS = {"cal": 192, "final": 256, "timing": 96, "extrap": 96, "double": 96}
CONTRASTS = ["a+", "a-", "b+", "b-", "swap", "nmda", "gabab"]
MAIN = [("D20", "C20"), ("D20net", "D20"), ("mid8net", "mid8"), ("mid8net", "P4")]
STEPS = ["C16", "C20", "C25", "C30", "C32"]
FITTED = ["F20", "F10", "Fvar"]
ADAPT = FITTED + [
    "mid8",
    "loose4",
    "rapid4",
    "tight8",
    "p54",
    "p57",
    "p34",
    "reference",
]
ARCHIVE = ROOT / "locked"
RESULT = ROOT / "results"
for d in (ARCHIVE, RESULT):
    d.mkdir(exist_ok=True)


def spec(source, kind="raw", models=()):
    return dict(source=source, kind=kind, models=list(models))


def catalogue():
    d = {k: spec(k) for k in STEPS + ["D20"] + ADAPT}
    d.update(
        {
            "P2nom": spec("prior", "C"),
            "P2event": spec("prior", "B"),
            "P2hybrid": spec("prior", "H"),
            "linear": spec("C20", "linear"),
            "P3": spec("C20", "constrained"),
            "P4": spec("C20", "memory"),
            "P4fast": spec("C16", "fast"),
        }
    )
    for label, k, name in [
        ("grid", 20, "h00"),
        ("patch", 20, "curve8192"),
        ("patch32", 32, "num32-16"),
        ("D20patch", 20, "adapt16-20-1024-2400-11"),
    ]:
        d[label] = spec("D20" if label.startswith("D20") else f"C{k}", "patch", [name])
    d["C20cell"] = spec("C20", "cells", [f"local-full-1-{s}-2048-3200" for s in SEEDS])
    d["C20long"] = spec("C20", "cells", ["sustain-20-2048-9600-11"])
    d["D20linear"] = spec("D20", "ridge", ["ridge-20-1024"])
    for name, count, steps in [("D20small", 2048, 3200), ("D20net", 8192, 9600)]:
        d[name] = spec(
            "D20", "cells", [f"refined-20-{count}-{steps}-{s}" for s in SEEDS]
        )
    for tag, weight in [("paired", "0"), ("gainloss", "0.05")]:
        d[tag] = spec("D20", "cells", [f"contrast-{s}-{weight}" for s in SEEDS])
    for name in FITTED + ["mid8", "tight8", "loose4", "rapid4", "p54", "p57"]:
        k = 1024 if name == "tight8" else 2048
        n = 20 if name == "F20" else 10 if name in ("rapid4", "loose4", "F10") else 5
        d[name + "linear"] = spec(
            name, "adaptive_ridge", [f"adaptive-ridge-{name}-{k}"]
        )
        d[name + "net"] = spec(
            name, "adaptive", [f"adaptive-{name}-full-{n}-{k}-3200-{s}" for s in SEEDS]
        )
    # Additional non-primary transport controls were specified with no
    # confirmation or final outcomes opened, after passing the 3% criterion.
    for label, arm, count, steps in [
        ("D20one", "one", 2048, 2400),
        ("D20shiftShort", "transport-gated", 2048, 2400),
        ("D20shift", "transport-gated", 8192, 9600),
    ]:
        d[label] = spec(
            "D20",
            "cells",
            [f"multitask-{arm}-{count}-{steps}-{seed}" for seed in SEEDS],
        )
    return d


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def file(label, kind):
    return MODELS / (label + (".npz" if "ridge" in kind else ".pt"))


def persist(p, q):
    body = json.dumps(q, sort_keys=True, indent=1) + "\n"
    if p.exists():
        assert p.read_text() == body
    else:
        p.write_text(body)


def freeze():
    import torch

    load()
    out = ARCHIVE / "freeze.json"
    table = catalogue()
    paths = {
        label: file(label, m["kind"]) for m in table.values() for label in m["models"]
    }
    missing = [s for s, p in paths.items() if not p.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} missing models including {missing[:4]}")
    for s, p in paths.items():
        if p.suffix == ".npz":
            continue
        ck = torch.load(p, weights_only=True)
        if "config" in ck:
            assert ck["step"] == ck["config"]["maxstep"] or s == "h00"
        else:
            assert ck["step"] == ck["cfg"]["steps"]
    persist(
        ARCHIVE / "layer_coefficients.json",
        json.loads((LOG / "layer_coefficients.json").read_text()),
    )
    from risk import RISK, dest

    thresholds = json.loads((LOG / "risk_fit.json").read_text())
    assert set(thresholds) == set(RISK)
    persist(ARCHIVE / "risk_thresholds.json", thresholds)
    deps = [
        *(dest(k) for k in RISK),
        ARCHIVE / "risk_thresholds.json",
        ROOT / "risk.py",
        ROOT / "engine.py",
        ROOT / "adapt_train.py",
        ROOT / "adapt_screen.py",
        ROOT / "cell_search.py",
        ROOT / "assay.py",
        ROOT / "cases.py",
        ARCHIVE / "layer_coefficients.json",
        ARCHIVE / "measurements.json",
        ARCHIVE / "reference_schedules.json",
        ARCHIVE / "candidates.json",
        ARCHIVE / "supplement.json",
        ARCHIVE / "numerical.json",
        ROOT / "NUMERICS_BUDGET.json",
        ROOT / "protocol.py",
        ROOT / "cells.py",
        ROOT / "learn.py",
        ROOT / "multitask.py",
        ROOT / "flow.py",
        ROOT / "adaptive.py",
        ROOT / "predict5.py",
        ROOT / "solver_inputs.py",
        ROOT / "cable" / "adaptive.cpp",
        ROOT / "cable" / "step.cpp",
        ROOT / "cable" / "core.h",
        ROOT / "cable" / "flow.h",
        ROOT / "PROTOCOL.md",
        ROOT / "SIMULATION_QUEUE.json",
        ROOT / "cable" / "policies.json",
        ROOT / "cable" / "packed.npz",
        ROOT / "cable" / "full.npz",
        ROOT / "TRAINING_QUEUE.json",
    ]
    body = dict(
        models=table,
        primary=MAIN,
        source_sha={str(p): sha(p) for p in deps + list(paths.values())},
    )
    persist(out, body)
    print("frozen", len(table), len(paths), sha(out))


def locked():
    load()
    p = ARCHIVE / "freeze.json"
    q = json.loads(p.read_text())
    from pathlib import Path

    for name, digest in q["source_sha"].items():
        assert sha(Path(name)) == digest, name
    assert q["models"] == catalogue()
    return q["models"]


if __name__ == "__main__":
    import sys

    if "--lock" in sys.argv:
        freeze()
    else:
        original = json.loads((ARCHIVE / "candidates.json").read_text())
        original.update(json.loads((ARCHIVE / "supplement.json").read_text()))
        assert all(catalogue()[k] == v for k, v in original.items())
        persist(
            ARCHIVE / "numerical.json",
            {k: v for k, v in catalogue().items() if k not in original},
        )
        print("registered", len(catalogue()))
