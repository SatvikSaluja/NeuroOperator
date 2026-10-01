"""Single-threaded CPU successive halving with exact update-level resumption at checkpoints."""

import copy
import csv
import hashlib
import json
import math
import os
import resource
import time
import traceback
from functools import lru_cache

import numpy as np
import torch
from common import CAP, LOG, MODELS, ROOT, atomic, lock, log, path, resources
from learn import Patch, load_data, loss_fn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
Q = json.loads((ROOT / "TRAINING_QUEUE.json").read_text())
SHA = (ROOT / "queue.sha").read_text().strip()
INDEX = LOG / "registry.json"
RESULTS = LOG / "RESULTS_SUMMARY.csv"
clock = time.monotonic


class Pause(Exception):
    pass


@lru_cache(maxsize=1)
def training(split, count, n, rep):
    return load_data(split, count, n, rep)


@lru_cache(maxsize=2)
def validation(n, rep):
    return load_data("val", Q["validation"], n, rep)


def identity(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def config(i, seed=11, count=None, split="train", n=20, steps=None):
    return {
        "version": 1,
        "manifest": SHA,
        "index": i,
        "seed": seed,
        "train": count or Q["train"],
        "split": split,
        "maxstep": steps or Q["stages"][-1][1],
        "cfg": dict(Q["screen"][i], n=n),
    }


def available(c):
    n = c["cfg"]["n"]
    return all(
        path(s, i, k).is_file()
        for s, count in [(c["split"], c["train"]), ("val", Q["validation"])]
        for i in range(count - 1, -1, -1)
        for k in (n, 40)
    )


@torch.no_grad()
def measure(m, val):
    m.eval()
    x, g, y = val
    q = torch.cat([m(x[i : i + 32], g[i : i + 32]) for i in range(0, len(y), 32)])
    d = y.sum(1)
    a = q.sum(1)
    rel = lambda a, d: (
        ((a - d).norm(dim=-1) / d.norm(dim=-1).clamp_min(1e-12)).mean().item()
    )
    power = lambda u: torch.fft.rfft(u)[:, 1:].abs().square().sum(-1)
    out = {
        "rel": rel(a, d),
        "upper": rel(q[:, 0], y[:, 0]),
        "deep": rel(q[:, 1], y[:, 1]),
        "power": (power(a) / power(d) - 1).abs().mean().item(),
        "peak": (a.abs().amax(-1) / d.abs().amax(-1) - 1).abs().mean().item(),
        "latency": (a.abs().argmax(-1) - d.abs().argmax(-1))
        .abs()
        .float()
        .mean()
        .item(),
    }
    assert np.isfinite(list(out.values())).all()
    return out


def guard(deadline):
    if clock() >= deadline or (ROOT / "STOP").exists() or not resources()["workers"]:
        raise Pause("time, resource or STOP limit")


def fit(c, goal, destination, deadline, checkpoint=40, notify=None, datasets=None):
    cfg = c["cfg"]
    n = cfg["n"]
    rep = cfg["rep"]
    seed = c["seed"]
    assert 0 < goal <= c["maxstep"] and goal % checkpoint == 0
    if datasets is None:
        train = training(c["split"], c["train"], n, rep)
        val = validation(n, rep)
    else:
        train, val = datasets
        assert len(train[0]) == c["train"] and len(val[0]) == Q["validation"]
    x, g, y = train
    torch.manual_seed(seed)
    m = Patch(cfg, x.shape[2])
    opt = (torch.optim.AdamW if cfg["opt"] == "adamw" else torch.optim.Adam)(
        m.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"]
    )
    generator = torch.Generator().manual_seed(10000 + seed)
    start = 0
    history = []
    best = None
    elapsed = 0.0
    peak = 0
    if destination.exists():
        r = torch.load(destination, weights_only=True)
        assert c == r["config"]
        m.load_state_dict(r["current"])
        opt.load_state_dict(r["optimizer"])
        generator.set_state(r["sampler"])
        torch.set_rng_state(r["rng"])
        start = r["step"]
        history = r["history"]
        best = r["best"]
        elapsed = r["seconds"]
        peak = r["rss"]
    else:
        m.normalize(x, y)
    start_time = clock()
    for step in range(start + 1, goal + 1):
        m.train()
        lr = cfg["lr"] * (
            0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - 1) / c["maxstep"]))
        )
        for param in opt.param_groups:
            param["lr"] = lr
        i = torch.randint(len(x), (cfg["batch"],), generator=generator)
        opt.zero_grad(set_to_none=True)
        yhat = m(x[i], g[i])
        loss = loss_fn(m, yhat, y[i], cfg["loss"])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            m.parameters(), cfg["clip"], error_if_nonfinite=True
        )
        opt.step()
        if step % checkpoint == 0:
            metrics = measure(m, val)
            history.append(
                dict(step=step, loss=loss.item(), grad=grad.item(), lr=lr, **metrics)
            )
            if best is None or metrics["rel"] < best["rel"]:
                best = dict(step=step, weights=copy.deepcopy(m.state_dict()), **metrics)
            peak = max(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            record = {
                "config": c,
                "step": step,
                "current": m.state_dict(),
                "best": best,
                "optimizer": opt.state_dict(),
                "rng": torch.get_rng_state(),
                "sampler": generator.get_state(),
                "history": history,
                "seconds": elapsed + clock() - start_time,
                "rss": peak,
                "params": sum(w.numel() for w in m.parameters()),
            }
            temp = destination.with_suffix(".tmp")
            torch.save(record, temp)
            temp.replace(destination)
            if notify:
                notify(step, best)
            guard(deadline)
    return dict(
        step=goal,
        params=sum(w.numel() for w in m.parameters()),
        seconds=elapsed + clock() - start_time,
        rss=peak,
        beststep=best["step"],
        **{k: v for k, v in best.items() if k not in ("step", "weights")},
    )


def write(index):
    atomic(INDEX, index)
    rows = []
    for name, r in index.items():
        if "rel" not in r:
            continue
        c = r["config"]
        rows.append(
            dict(
                name=name,
                **{k: c[k] for k in ("split", "train", "index", "seed")},
                **c["cfg"],
                **{k: v for k, v in r.items() if k != "config"},
            )
        )
    if rows:
        tmp = RESULTS.with_suffix(".tmp")
        with tmp.open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        tmp.replace(RESULTS)
        leaders = {}
        for n in sorted({a["n"] for a in rows}):
            leaders[n] = min((x for x in rows if x["n"] == n), key=lambda a: a["rel"])
        atomic(LOG / "BEST_MODELS.json", leaders)


def main():
    index = json.loads(INDEX.read_text()) if INDEX.exists() else {}
    deadline = clock() + CAP["training_hours"] * 3600
    status = {"pid": os.getpid(), "start": time.time(), "completed": len(index)}

    def update(reason, **extra):
        atomic(
            LOG / "training.json",
            dict(status, reason=reason, updated=time.time(), **extra),
        )

    def execute(label, c, step):
        guard(deadline)
        if label in index:
            assert index[label]["config"] == c
            if index[label].get("failed") or index[label]["step"] >= step:
                return
        while not available(c):
            update("waiting for complete pairs", name=label, target=step)
            time.sleep(15)
            guard(deadline)
        if (
            sum(f.stat().st_size for f in MODELS.glob("*.pt"))
            > CAP["max_model_gib"] * 2**30
        ):
            raise Pause("storage cap")
        dest = MODELS / (label + ".pt")
        update("fitting", name=label, target=step)
        log("fit_start", label=label, goal=step, config=identity(c))

        def notify(s, b):
            update("fitting", name=label, step=s, target=step, rel=b["rel"])

        try:
            result = fit(c, step, dest, deadline, Q["checkpoint"], notify)
        except Pause:
            raise
        except Exception:
            log("fit_failed", label=label, error=traceback.format_exc())
            index[label] = {"config": c, "failed": True}
            write(index)
            if (
                sum(r.get("failed", False) for r in index.values())
                >= CAP["max_failures"]
            ):
                raise
            return
        index[label] = dict(config=c, **result)
        status["completed"] = sum("rel" in v for v in index.values())
        write(index)
        log("fit_done", label=label, **result)
        print(
            label,
            step,
            round(result["rel"], 5),
            round(result["seconds"], 2),
            flush=True,
        )

    try:
        update("starting")
        ids = list(range(len(Q["screen"])))
        for keep, steps in Q["stages"]:
            for i in ids[:keep]:
                execute(f"h{i:02}", config(i), steps)
            ids = sorted(
                [i for i in ids[:keep] if "rel" in index[f"h{i:02}"]],
                key=lambda i: index[f"h{i:02}"]["rel"],
            )
            assert ids
            log("halving", steps=steps, ranking=ids)
        leader = ids[0]
        # No held-out data participate in selection. Separate numerical step budgets.
        for i in ids[:2]:
            for seed in Q["replications"]:
                execute(f"seed{i}-{seed}", config(i, seed), Q["curve_steps"])
        for count in Q["curve"][:4]:
            if count != Q["train"]:
                execute(f"curve{count}", config(leader, count=count), Q["curve_steps"])
        for n in Q["numerical"]:
            for i in sorted({leader, 1}):
                execute(
                    f"num{n}-{i}",
                    config(
                        i, count=Q["numerical_count"], n=n, steps=Q["numerical_steps"]
                    ),
                    Q["numerical_steps"],
                )
        for count in Q["random_curve"]:
            execute(
                f"random{count}",
                config(leader, count=count, split="random"),
                Q["curve_steps"],
            )
        for count in Q["curve"][4:]:
            execute(f"curve{count}", config(leader, count=count), Q["curve_steps"])
        update("finished", winner_screen=leader)
    except Pause as e:
        update("paused", detail=str(e))
        log("fit_pause", reason=str(e))
    except BaseException:
        update("error")
        log("fit_error", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    with lock("train"):
        main()
