"""Extract only the training and validation donors in the locked manifest."""

import json, csv, hashlib, datetime
from pathlib import Path
import numpy as np, h5py
from windows9 import window

P = Path("phase10")
C = P / "cache/human"
man = json.load(open(P / "DANDI_DONORS.json"))
fetch = {r["asset_id"]: r for r in json.load(open(P / "fetch_manifest.json"))}
items = []
donors = []
for rec in man["records"]:
    if rec["split"] == "test":
        continue
    f = C / (rec["asset_id"] + ".nwb")
    status = fetch.get(rec["asset_id"], {})
    if "error" in status or not f.exists():
        donors.append(dict(**rec, used=0, error=status.get("error", "missing file")))
        continue
    raw = f.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != status["sha256"]:
        raise ValueError("file hash changed")
    with open(P / "access.jsonl", "a") as log:
        log.write(
            json.dumps(
                dict(
                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    asset=rec["asset_id"],
                    donor=rec["donor"],
                    split=rec["split"],
                    purpose="train-validation extraction",
                    sha256=sha,
                )
            )
            + "\n"
        )
        log.flush()
    traces = []
    failed = []
    with h5py.File(f, "r") as h:
        subject = h["general/subject/subject_id"][()]
        if isinstance(subject, bytes):
            subject = subject.decode()
        if subject.replace("_", "-") != rec["donor"].removeprefix("sub-"):
            raise ValueError((subject, rec["donor"]))
        acquisition = {
            int(v.attrs["sweep_number"]): v for v in h["acquisition"].values()
        }
        if len(acquisition) != len(h["acquisition"]):
            raise ValueError("duplicate response sweep")
        for key, u in h["stimulus/presentation"].items():
            sweep = int(u.attrs["sweep_number"])
            if sweep not in acquisition:
                failed.append((key, "no paired voltage"))
                continue
            try:
                x, y, amp, count, rate, t = window(
                    u, acquisition[sweep], "Long Square", True
                )
                traces.append(
                    dict(
                        x=x,
                        y=y,
                        amp=amp,
                        count=count,
                        rate=rate,
                        sweep=sweep,
                        stimulus=key,
                    )
                )
            except Exception as e:
                failed.append((key, str(e)[:180]))
    if traces:
        np.savez_compressed(
            P / "cache" / f"human-{rec['asset_id']}.npz",
            **{
                "x": np.stack([r["x"] for r in traces]),
                "y": np.stack([r["y"] for r in traces]),
                "amp": np.array([r["amp"] for r in traces]),
                "count": np.array([r["count"] for r in traces]),
                "rate": np.array([r["rate"] for r in traces]),
                "sweep": np.array([r["sweep"] for r in traces]),
                "stimulus": np.array([r["stimulus"] for r in traces]),
            },
        )
    donors.append(dict(**rec, used=len(traces), failed=len(failed), failures=failed))
with open(P / "trainval.csv", "w") as f:
    w = csv.DictWriter(f, list(donors[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(donors)
print(
    "assets",
    len(donors),
    "with valid traces",
    sum(int(r["used"]) > 0 for r in donors),
    "traces",
    sum(int(r["used"]) for r in donors),
    "test assets opened",
    0,
)
