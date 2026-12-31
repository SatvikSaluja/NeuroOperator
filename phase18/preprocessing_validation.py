from common18 import *
import h5py, hashlib, re

sys.path.insert(0, "phase9")
from windows9 import window


def txt(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def field(obj, key):
    return txt(obj[key][()]) if key in obj else ""


def raw(folder, r):
    guard()
    i = r["cell"]
    out = C / f"full{i}.json"
    if out.exists():
        return json.load(open(out))
    path = (C / "fresh" if folder == "fresh" else Path(folder) / "cache") / f"{i}.nwb"
    if not path.exists():
        path = C / "archive" / path.name
    with path.open("rb") as g:
        assert hashlib.file_digest(g, "sha256").hexdigest() == r["sha256"]
    f = h5py.File(path, "r")
    assert int(field(f, "general/aibs_specimen_id")) == i
    old = (
        None
        if folder == "fresh" or not path.with_name(f"allen{i}.npz").exists()
        else np.load(path.with_name(f"allen{i}.npz"))
    )
    rows = []
    traces = {}
    steps = {}
    for k, u in f["stimulus/presentation"].items():
        if field(u, "aibs_stimulus_name") != "Long Square":
            continue
        v = f["acquisition/timeseries/" + k]
        el = field(v, "electrode_name")
        loc = field(f, el + "/location")
        flags = []
        layer = re.search(r"layer\s*([0-9/]+)", loc.lower())
        if layer and layer[1] != str(
            r.get("layer", r.get("stratum", "5").split("_")[0])
        ):
            flags.append("layer_conflict")
        selected = k in r["order"]
        use = selected and r["eligible"]
        why = "" if use else "ineligible_cell" if selected else "outside_positive_panel"
        row = dict(
            donor=r["donor"],
            cell=i,
            sweep=k,
            source=folder,
            electrode=el,
            location=loc,
            temperature=field(f, "general/temperature")
            or field(f, el + "/temperature")
            or "unknown",
            bias_A=field(v, "bias_current"),
            bridge_ohms=field(v, "bridge_balance"),
            access_raw=field(v, "initial_access_resistance"),
            seal_raw=field(v, "seal"),
            rate=u["starting_time"].attrs["rate"],
            current_unit=txt(u["data"].attrs["unit"]),
            voltage_unit=txt(v["data"].attrs["unit"]),
            amplitude_pA=float(u["aibs_stimulus_amplitude_pa"][()]),
            eligible=int(use),
        )
        try:
            factors = tuple(float(a["data"].attrs["conversion"]) for a in [u, v])
            assert list(f["general/generated_by"][()]) == [
                b"pipeline",
                b"IVSCC",
                b"version",
                b"1.0",
            ]
            row.update(
                pipeline="IVSCC 1.0",
                current_factor=factors[0],
                voltage_factor=factors[1],
            )
            assert (row["current_unit"], row["voltage_unit"]) + factors in [
                ("Amps", "Volts", 1.0, 1.0),
                ("Amps", "Volts", 1e-12, 0.001),
                ("A", "V", 1.0, 1.0),
            ] and all(float(a["data"].attrs.get("offset", 0)) == 0 for a in [u, v])
            _, prev, amp, _, rate, t = window(u, v, "Long Square", False)
            y = v["data"][:].astype(float) * 1000
            x = u["data"][:].astype(float) * 1e12
            end = t + rate
            pre = y[t - rate // 20 : t]
            tail = y[t:end]
            row.update(
                onset_s=t / rate,
                offset_s=end / rate,
                length_s=len(y) / rate,
                missing=int((~np.isfinite(y)).sum() + (~np.isfinite(x)).sum()),
                holding_pA=x[t - 1],
                amplitude_error_pA=x[t] - x[t - 1] - amp,
                rest=pre.mean(),
                variance=pre.var(),
                drift=pre[-rate // 100 :].mean() - pre[: rate // 100].mean(),
                response=tail.max() - pre.mean(),
            )
            if row["missing"] or len(y) < end or len(pre) != rate // 20:
                raise ValueError("missing or incomplete")
            if abs(row["drift"]) > 2:
                flags.append("drift")
            if pre.std() > 2:
                flags.append("baseline_noise")
            if tail.min() < -120 or tail.max() > 80:
                flags.append("extreme")
            for val in [tail.min(), tail.max()]:
                ids = np.flatnonzero(tail == val)
                if len(ids) >= rate // 1000 and np.any(
                    ids[rate // 1000 - 1 :] - ids[: len(ids) - rate // 1000 + 1]
                    == rate // 1000 - 1
                ):
                    flags.append("flat_extreme")
                    break
            if abs(float(v["aibs_stimulus_amplitude_pa"][()]) - amp) > 0.01:
                flags.append("amplitude_metadata")
            bins = (
                t
                + np.rint(
                    np.arange(-15, int((len(y) - t) * 2000 / rate) + 1) * rate / 2000
                ).astype(int)
                - 1
            )
            trace = y[bins[bins < len(y)]]
            row.update(
                native_count=len(spikes(y[t - 1 : end])),
                count=len(spikes(trace[15:2016])),
                sample_shift_ms=-1000 / rate,
            )
            if row["count"] != row["native_count"]:
                flags.append("count_mismatch")
            if selected:
                j = r["order"].index(k)
                if old is not None:
                    np.testing.assert_allclose(
                        old["y"][j], trace[:128], rtol=0, atol=1e-5
                    )
                np.testing.assert_allclose(prev, trace[:128], rtol=0, atol=1e-5)
                if old is not None:
                    assert abs(amp / 1000 - old["a"][j]) < 1e-8
                traces[k] = trace
                steps[k] = amp / 1000
        except (ValueError, IndexError) as e:
            if selected:
                raise
            why = str(e)
            flags.append("invalid_step")
        row.update(flags="|".join(flags), excluded=why)
        rows.append(row)
    if r["eligible"]:
        n = min(map(len, traces.values()))
        assert n >= 2048
        save(
            C / f"cell{i}.npz",
            a=[steps[k] for k in r["order"]],
            y=np.stack([traces[k][:n] for k in r["order"]]),
        )
    f.close()
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, default=lambda a: a.item()))
    tmp.replace(out)
    print(i, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for j, (folder, r) in enumerate(panel()):
            if j % 3 == int(sys.argv[1]):
                raw(folder, r)
    else:
        allrows = []
        manifest = []
        qc = []
        for folder, r in panel():
            rows = raw(folder, r)
            allrows.extend(rows)
            manifest.append(
                {
                    **{
                        k: r[k]
                        for k in [
                            "donor",
                            "cell",
                            "file",
                            "eligible",
                            "sha256",
                            "version",
                            "url",
                            "utc",
                        ]
                    },
                    "source": folder,
                    "order": " ".join(r["order"]),
                    "role": "excluded"
                    if not r["eligible"]
                    else "train"
                    if folder == "phase15"
                    else "diagnostic",
                }
            )
            for level in ["cell", "donor"]:
                a = dict(
                    level=level,
                    id=r[level],
                    source=folder,
                    n=len(rows),
                    included=sum(z["eligible"] for z in rows),
                    flagged=sum(bool(z["flags"]) for z in rows),
                )
                for key in [
                    "rest",
                    "variance",
                    "drift",
                    "amplitude_pA",
                    "response",
                    "native_count",
                    "missing",
                ]:
                    vals = [z[key] for z in rows if key in z]
                    a[key] = np.mean(vals) if vals else np.nan
                qc.append(a)
        assert len(set(r["donor"] for r in manifest)) == len(manifest) == 76
        for name, frame in [
            ("donor_manifest", manifest),
            ("biological_qc", qc),
            ("sweep_quality", allrows),
            ("excluded_recordings", [r for r in allrows if r["excluded"]]),
        ]:
            write(P / (name + ".csv"), frame)
        (C / "QC_PASS").write_text("76 archived files validated\n")
