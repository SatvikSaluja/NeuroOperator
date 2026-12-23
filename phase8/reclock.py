from network import *
import subprocess, os

d = stack("scale128-", 6)
rows = []
comp = []
with subprocess.Popen(
    [os.environ["SIM"], "phase8/refchecks.py", "phase8/design.json", "clock"],
    text=True,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
) as proc:
    for s in seeds:
        net = model("frozen", s)
        for i in [0, *range(6)]:
            f = C / f"pair-{s}-{i}.npz"
            if f.exists():
                continue
            x, p, m = [d[k][i : i + 1] for k in ["x", "p", "m"]]

            def run_solver():
                print(i, file=proc.stdin, flush=True)
                return float(proc.stdout.readline())

            def run_ml():
                start = time.perf_counter()
                v = forecast(net, x, p, m)[0]
                t = time.perf_counter() - start
                np.testing.assert_allclose(
                    np.load(C / f"time128frozen{s}.npz")["a"][i], v, atol=1e-6, rtol=0
                )
                return t

            if i == 0:
                run_solver()
                run_ml()
            if (i + s) % 2:
                t, u = run_solver(), run_ml()
            else:
                u, t = run_ml(), run_solver()
            save(f, lambda w: np.savez(w, solver=t, model=u))
        v = stack(f"pair-{s}-", 6)
        ref = next(
            r
            for r in csv.DictReader(open(P / "cost.csv"))
            if r["arm"] == "frozen" and int(r["seed"]) == s and int(r["n"]) == 128
        )
        pred = np.load(C / f"time128frozen{s}.npz")["a"]
        base = d["10"]
        a, l, h = ci((err(pred, d["80"]) - err(base, d["80"])).mean(1))
        diff = v["solver"] - v["model"]
        t, lo, hi = ci(diff)
        rows.append(
            dict(
                seed=s,
                **score(pred, d["80"]),
                solver_mV=score(base, d["80"])["mV"],
                solver_relative=score(base, d["80"])["relative"],
                delta=a,
                low=l,
                high=h,
                model_ms=np.median(v["model"]) * 1000,
                solver_ms=np.median(v["solver"]) * 1000,
                mean_saved_s=t,
                lo_s=lo,
                hi_s=hi,
                break_even=np.ceil(float(ref["setup"]) / t) if t > 0 else "never",
            )
        )
    proc.stdin.close()
write("reclock", rows)
