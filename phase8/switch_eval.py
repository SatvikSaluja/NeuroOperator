from probes import hidden, standard, labels
from cell import load
from shared import np, torch, seeds, stack, write, ci, err, metrics

d = stack("L5test", 24)
actual = np.vstack(stack("switch", 24)["y"])[:, 32:]
truth = actual - np.vstack(d["y"])[:, 32:]
rows = []
paired = []
controls = []
by = {k: [] for k in ["edit", "clamp"]}
idx = np.random.default_rng(803).integers(24, size=(2000, 24))
with torch.no_grad():
    for s in seeds:
        residuals = {}
        for arm in ["adapt", "random", "shuffle"]:
            m = load("scratch" if arm == "random" else "adapt", s, arm == "random")
            H, V, *_ = hidden(m, "train")
            h, Y, x, base = hidden(m, "test")
            mu = H.mean((0, 1))
            sd = H.std((0, 1)) + 1e-6
            X = standard(H, mu, sd)
            if arm == "shuffle":
                V = np.random.default_rng(s).permutation(V)
            W = np.linalg.solve(X.T @ X + np.eye(24), X.T @ (V - V.mean(0)))
            r = standard(h, mu, sd) @ W + V.mean(0) - Y
            residuals[arm] = (r * r).reshape(24, -1, 8).sum(1)
            if arm != "adapt":
                continue
            u = W[:, 2] / sd
            state = torch.FloatTensor(h[:, 31] + 0.05 * u / (u @ u))[None]
            o = m.blocks(m.lift(x[:, :, 32:]).transpose(1, 2), state)[0]
            edit = m.read(o.transpose(1, 2)).squeeze(1)
            z = x.clone()
            z[:, 5, 32:] += 0.3
            for action, pred in [("edit", edit), ("clamp", m(z)[:, 32:])]:
                v = pred.numpy() * 30 - 65
                delta = v - base[:, 32:]
                scores = metrics(delta, truth)
                by[action].append(
                    (err(delta, truth) - err(0, truth)).reshape(24, 4).mean(1)
                )
                rows.append(
                    dict(
                        action=action,
                        seed=s,
                        mV=scores["mV"],
                        relative=scores["relative"],
                        excluded=scores["constant"],
                        zero_mV=err(0, truth).mean(),
                        cosine=np.vdot(delta, truth)
                        / np.linalg.norm(delta)
                        / np.linalg.norm(truth),
                        edited_F1=metrics(v, actual)["F1"],
                    )
                )
        controls.append(
            [residuals[k] - residuals["adapt"] for k in ("random", "shuffle")]
        )
for k, vs in by.items():
    e, l, h = ci(np.mean(vs, 0))
    paired.append(dict(action=k, delta=e, low=l, high=h))
# Recompute total sum of squares around each bootstrap sample's own mean.
Y = Y.reshape(24, -1, 8)
sums = Y.sum(1)
sq = (Y * Y).sum(1)
out = []
for k, numerator in zip(["random", "shuffle"], np.mean(controls, 0)):

    def contrast(i):
        return numerator[i].sum(1) / (
            sq[i].sum(1) - sums[i].sum(1) ** 2 / (24 * Y.shape[1])
        )

    point = contrast(np.arange(24)[None])[0]
    lo, hi = np.percentile(contrast(idx), [2.5, 97.5], axis=0)
    for j, target in enumerate(labels):
        out.append(
            dict(control=k, target=target, delta_R2=point[j], low=lo[j], high=hi[j])
        )
write("switch", rows)
write("switch_pairs", paired)
write("probe_pairs", out)
