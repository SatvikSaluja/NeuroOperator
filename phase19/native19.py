from pathlib import Path
import numpy as np, json, h5py, sys, hashlib

sys.path.insert(0, "phase18")
from common18 import guard, write, spikes, save

P = Path("phase19")
C = P / "cache"
D = C / "external"


def txt(k):
    return k.decode() if isinstance(k, bytes) else str(k)


def units(series, name):
    d = series["data"]
    assert txt(d.attrs["unit"]) == name
    return d[:].astype(float) * float(d.attrs["conversion"]) + float(
        d.attrs.get("offset", 0)
    )


def inspect(r):
    s = r["subject"]
    path = D / (s + ".nwb")
    m = path.with_suffix(".json")
    if not m.exists():
        return dict(**r, eligible=False, error="missing"), []
    meta = json.load(open(m))
    exp = r["role"] in ["external", "protocol"]
    rows = []
    traces = {}
    with path.open("rb") as g:
        assert hashlib.file_digest(g, "sha256").hexdigest() == meta["sha"]
    with h5py.File(path) as f:
        who = txt(f["general/subject/subject_id"][()])
        species = txt(f["general/subject/species"][()])
        assert "sub-" + who == s and species.lower() == "homo sapiens"
        for k, u in f["stimulus/presentation"].items():
            row = dict(subject=s, sweep=k, eligible=False)
            rows.append(row)
            try:
                if txt(u["data"].attrs["unit"]) != "amperes":
                    raise ValueError("not current stimulus")
                v = f[
                    "acquisition/"
                    + (k.replace("Stim_", "Vm_") if exp else k.replace("_DA", "_AD"))
                ]
                x = units(u, "amperes") * 1e12
                y = units(v, "volts") * 1000
                rate = float(u["starting_time"].attrs["rate"])
                row.update(
                    hz=rate,
                    conversion=v["data"].attrs["conversion"],
                    annotation=txt(v.attrs.get("stimulus_description", ""))[:40],
                )
                if exp:
                    if (
                        txt(v.attrs.get("description", "")) != "Vm (Volt)"
                        or v["data"].attrs["conversion"] != 1e-12
                    ):
                        raise ValueError("ambiguous source")
                    y = v["data"][:].astype(float) * 1000
                if (
                    rate < 1e4
                    or rate != v["starting_time"].attrs["rate"]
                    or not np.allclose(
                        u["starting_time"][()],
                        v["starting_time"][()],
                        atol=1e-7,
                        rtol=0,
                    )
                ):
                    raise ValueError("clock")
                idx = np.flatnonzero(np.abs(np.diff(x)) > 0.1) + 1
                valid = []
                for t, end in zip(idx, idx[1:]):
                    if not 0.8 - 1e-4 <= (end - t) / rate <= 1.2:
                        continue
                    amp = x[t] - x[t - 1]
                    if not 19.999 <= amp <= 1400.001 or abs(x[end] - x[t - 1]) > 0.1:
                        continue
                    start = t - int(np.ceil(0.008 * rate))
                    if (
                        start < 0
                        or len(y) < end
                        or not np.isfinite(y[start:end]).all()
                        or not np.isfinite(x[start : end + 1]).all()
                    ):
                        continue
                    if np.ptp(x[t:end]) > 0.1 or np.ptp(x[start:t]) > 0.1:
                        continue
                    valid.append((t, end, amp))
                if len(valid) != 1:
                    raise ValueError("noneligible step")
                t, end, amp = valid[0]
                indices = t - 1 + np.rint(np.arange(-15, 113) * rate / 2000).astype(int)
                z = y[indices]
                rest = np.median(y[t - int(0.008 * rate) : t])
                row.update(
                    pA=amp, holding=x[t - 1], pre=rest, duration=(end - t) / rate
                )
                if not -120 <= rest <= -20:
                    raise ValueError("prestimulus")
                native = (
                    spikes(y[indices[0] : indices[-1] + 1]) * 1000 / rate
                ).tolist()
                row.update(
                    native_times=json.dumps(native), count=len(spikes(z)), eligible=True
                )
                traces[k] = (amp / 1000, z)
            except (ValueError, AssertionError, KeyError, IndexError) as e:
                row["error"] = str(e) or "units"
    order = sorted(traces, key=lambda k: hashlib.sha256(f"{s}:{k}".encode()).digest())
    eligible = len(order) >= 7
    if eligible:
        save(
            C / (s + ".npz"),
            a=[traces[k][0] for k in order],
            y=[traces[k][1] for k in order],
        )
    return dict(**meta, order=order, eligible=eligible), rows


if __name__ == "__main__":
    role = sys.argv[1]
    meta = []
    rows = []
    for rec in json.load(
        open(
            P
            / (
                "external.json"
                if role in ["external", "protocol"]
                else "replication.json"
            )
        )
    ):
        if rec["role"] != role:
            continue
        guard()
        result, items = inspect(rec)
        meta.append(result)
        rows += items
        print(rec["subject"], len(result.get("order", [])), flush=True)
    write(P / f"{role}_qc.csv", rows)
    out = P / f"{role}_manifest.json"
    if out.exists():
        # Retrieval dates vary on a later download. The original content and split must not.
        def stable(records):
            return [{k: v for k, v in row.items() if k != "utc"} for row in records]

        assert stable(json.loads(out.read_text())) == stable(meta)
    else:
        out.write_text(json.dumps(meta, indent=2))
