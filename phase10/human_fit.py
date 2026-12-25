"""Fit fixed-budget models on training donors only; never reads test NWBs."""

import os, sys, csv, json, hashlib, time, datetime
from pathlib import Path

sys.path[:0] = ["phase6", "phase7", "phase8"]
import torch, numpy as np
from fit import features, Net
from cell import load, forward
from common import metrics


def check():
    if (
        datetime.datetime.now(datetime.timezone.utc)
        >= datetime.datetime(2026, 12, 31, 20, tzinfo=datetime.timezone.utc)
        or (P / "STOP").exists()
    ):
        raise SystemExit("Phase 10 cutoff or STOP")
    for bat in Path("/sys/class/power_supply").glob("BAT*/capacity"):
        if (
            int(bat.read_text()) < 35
            and (bat.parent / "status").read_text().strip() == "Discharging"
        ):
            raise SystemExit("battery reserve")


P = Path("phase10")
C = P / "cache"
DATA = {}
held = {}
manifest = json.load(open(P / "DANDI_DONORS.json"))
draws = json.load(open(P / "HUMAN_DRAWS.json"))["draws"]
for row in csv.DictReader(open(P / "trainval.csv")):
    if row["split"] not in ("train", "validation") or int(row["used"]) == 0:
        continue
    with np.load(C / f"human-{row['asset_id']}.npz") as f:
        x, y, sw = f["x"], f["y"], f["sweep"]
    order = sorted(
        range(len(sw)),
        key=lambda i: hashlib.sha256(f"{row['asset_id']}:{sw[i]}".encode()).hexdigest(),
    )
    testidx = order[-1] if len(order) > 1 else -1
    a = (
        np.array([i for i in range(len(sw)) if i != testidx])
        if testidx >= 0
        else np.arange(len(sw))
    )
    b = np.array([testidx]) if testidx >= 0 else np.array([], int)
    if row["split"]=="validation": a=np.arange(len(sw))
    DATA[row["donor"]] = (x[a], y[a])
    held[row["donor"]] = (x[b], y[b])


def stack(donors, which="train"):
    vals = []
    for d in donors:
        source = DATA if which == "train" else held
        if len(source[d][0]):
            vals.append(source[d])
    if not vals:
        return None
    x = np.concatenate([a for a, b in vals])
    y = np.concatenate([b for a, b in vals])
    z = np.zeros((len(x), 3, 128))
    z[:, 0] = x
    inp = features(z, np.ones((len(x), 4)))
    return inp, torch.FloatTensor((y + 65) / 30), y


def valdata():
    ids = [
        r["donor"]
        for r in csv.DictReader(open(P / "trainval.csv"))
        if r["split"] == "validation" and int(r["used"])
    ]
    return stack(ids)


def score(model, data):
    if data is None:
        return None
    x, t, y = data
    with torch.no_grad():
        v = forward(model, "adapt", (x, None, None, None))[0].numpy() * 30 - 65
    r = metrics(v, y)
    return {k: r[k] for k in ["mV", "relative", "F1", "F05", "countMAE", "obs", "pred"]}


torch.set_num_threads(1)
prefix = "human"
if os.getenv("ELIGIBLE")=="1":
    prefix="eligible"
    pool=[r["donor"] for r in csv.DictReader(open(P/"trainval.csv")) if r["split"]=="train" and int(r["used"])>=2]
    assert len(pool)>=16
    draws={str(n):[sorted(pool,key=lambda donor:hashlib.sha256(f"eligible10|{i}|{donor}".encode()).hexdigest())[:n] for i in range(5)] for n in [1,2,4,8,16]}
    (P/"eligible_draws.json").write_text(json.dumps(draws,indent=2))
result_path = P / f"{prefix}-fit-results.csv"
cache = P / "cache/models"
cache.mkdir(parents=True, exist_ok=True)
out = list(csv.DictReader(open(result_path))) if result_path.exists() else []
done = {(int(r["n"]), int(r["draw"]), int(r["seed"]), r["method"]) for r in out}
vdata = valdata()
for n in [0, 1, 2, 4, 8, 16]:
    reps = range(1) if n == 0 else range(5)
    for draw in reps:
        ids = list(draws[str(n)][draw]) if n else []
        if set(ids)-DATA.keys():
            print("missing donors",n,draw,sorted(set(ids)-DATA.keys()),flush=True)
            continue
        train = stack(ids)
        within = stack(ids, "within")
        for seed in [11, 29, 67]:
            methods = ["pretrained"] if n == 0 else ["pretrained", "scratch"]
            for method in methods:
                if (n, draw, seed, method) in done:
                    continue
                check()
                torch.manual_seed(seed + draw * 1000 + n * 100)
                model = load("adapt", seed, True)
                if method == "scratch":
                    torch.manual_seed(seed + draw * 1000 + n * 100)
                    for module in model.modules():
                        if hasattr(module, "reset_parameters"):
                            module.reset_parameters()
                elapsed = 0.0
                start = 0
                hist = []
                opt = torch.optim.Adam(model.parameters(), lr=0.002)
                ck = cache / f"{prefix}-{method}-n{n}-d{draw}-s{seed}.pt"
                if n:
                    if ck.exists():
                        state = torch.load(ck, weights_only=False)
                        start = state["step"]
                        hist = state["hist"]
                        elapsed = state["seconds"]
                        model.load_state_dict(state["model"])
                        opt.load_state_dict(state["optimizer"])
                    x, t, _ = train
                    t0 = time.perf_counter()
                    for step in range(start, 300):
                        check()
                        ix = np.random.default_rng([seed, draw, n, step]).integers(
                            len(x), size=16
                        )
                        opt.param_groups[0]["lr"] = float(
                            0.0001 + 0.00095 * (1 + np.cos(np.pi * step / 299))
                        )
                        pred = forward(model, "adapt", (x[ix], None, None, None))[0]
                        loss = torch.nn.functional.mse_loss(pred, t[ix])
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 1, error_if_nonfinite=True
                        )
                        opt.step()
                        hist.append(float(loss.detach()))
                        if (step + 1) % 100 == 0:
                            state = dict(
                                step=step + 1,
                                hist=hist,
                                seconds=elapsed + time.perf_counter() - t0,
                                model=model.state_dict(),
                                optimizer=opt.state_dict(),
                            )
                            tmp = ck.with_suffix(".tmp")
                            torch.save(state, tmp)
                            tmp.replace(ck)
                    state = torch.load(ck, weights_only=False)
                    model.load_state_dict(state["model"])
                    elapsed = state["seconds"]
                model.eval()
                for cohort, d in [("validation", vdata), ("within", within)]:
                    s = score(model, d)
                    out.append(
                        dict(
                            n=n,
                            draw=draw,
                            seed=seed,
                            method=method,
                            cohort=cohort,
                            train_donors=len(ids),
                            seconds=elapsed,
                            **(s or {}),
                        )
                    )
                with open(result_path.with_suffix(".tmp"), "w") as f:
                    w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
                    w.writeheader()
                    w.writerows(out)
                result_path.with_suffix(".tmp").replace(result_path)
                print("complete", n, draw, seed, method, flush=True)
