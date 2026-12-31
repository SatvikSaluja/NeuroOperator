from preprocessing_validation import *

group = sys.argv[1] if len(sys.argv) > 1 else "fresh"
assert group in ["fresh", "shift", "historical"]
if group == "historical":
    target = []
    (C / "fresh").mkdir(exist_ok=True)
    for row in json.load(open(P / "human_audit.json"))["historical"]:
        meta = dict(row, cell=int(row["cell"]), stratum=row["group"])
        dest = C / "fresh" / f"{meta['cell']}.nwb"
        old = Path("phase9/cache") / dest.name
        if not old.exists():
            old = C / "archive" / dest.name
        if not dest.exists():
            dest.symlink_to(old.resolve())
        assert dest.samefile(old)
        dest.with_suffix(".json").write_text(json.dumps(meta))
        target.append(meta)
else:
    target = json.load(
        open(P / ("panel.json" if group == "fresh" else "shift_panel.json"))
    )


def inspect(r):
    i = r["cell"]
    path = C / "fresh" / f"{i}.nwb"
    key = path.with_suffix(".json")
    if not key.exists():
        return dict(**r, eligible=False, error="download missing", order=[])
    assert all(r[k] == v for k, v in json.loads(key.read_text()).items() if k in r)
    info = json.loads(key.read_text())
    with h5py.File(path) as f:
        seq = []
        info["version"] = field(f, "nwb_version")
        for k, u in f["stimulus/presentation"].items():
            if field(u, "aibs_stimulus_name") != "Long Square":
                continue
            try:
                _, _, a, *_ = window(
                    u, f["acquisition/timeseries/" + k], "Long Square", False
                )
            except ValueError:
                continue
            if 20 <= a <= 1400:
                seq.append(k)
    info.update(
        order=sorted(seq, key=lambda k: hashlib.sha256(f"{i}:{k}".encode()).digest()),
        eligible=len(seq) >= 7,
    )
    return info


rows = []
manifest = []
qc = []
if group == "shift":
    # Allow validation of cached donors while the remaining downloads are pending.
    target.sort(key=lambda s: not (C / "fresh" / f"{s['cell']}.json").exists())
for r in target:
    guard()
    dest = C / f"info{r['cell']}.json"
    if dest.exists():
        s = json.loads(dest.read_text())
    else:
        s = inspect(r)
        if "error" not in s:
            raw("fresh", s)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(s))
            tmp.replace(dest)
    manifest.append(s)
    if "error" in s:
        continue
    records = raw("fresh", s)
    rows += records
    q = dict(
        cell=r["cell"],
        donor=r["donor"],
        n=len(records),
        included=sum(x["eligible"] for x in records),
        flagged=sum(bool(x["flags"]) for x in records),
    )
    for k in [
        "rest",
        "variance",
        "amplitude_pA",
        "response",
        "native_count",
        "missing",
    ]:
        v = [x[k] for x in records if k in x]
        q[k] = np.mean(v) if v else np.nan
    qc.append(q)
if group == "shift" and "--partial" in sys.argv:
    raise SystemExit(0)
for k in ["cell", "donor"]:
    ids = {r[k] for r in manifest}
    assert len(ids) == len(target) and not ids & {r[k] for _, r in panel()}
    if group != "fresh":
        assert not ids & {r[k] for r in json.load(open(P / "panel.json"))}
for name, g in [
    ("sweep_quality", rows),
    ("excluded_recordings", [x for x in rows if x["excluded"]]),
    ("qc", qc),
]:
    write(P / f"{group}_{name}.csv", g)
f = P / f"{group}_sources.json"
if f.exists():
    assert json.loads(f.read_text()) == manifest
else:
    f.write_text(json.dumps(manifest, indent=2))
print(
    "eligible",
    sum(s["eligible"] for s in manifest),
    "missing",
    sum("error" in s for s in manifest),
)
