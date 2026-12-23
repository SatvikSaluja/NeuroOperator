from probes import *

results = []
d = stack("L5test", 24)
truth = np.vstack(d["edited"])[:, 32:] - np.vstack(d["y"])[:, 32:]
with torch.no_grad():
    for seed in seeds:
        for arm in ["adapt", "random"]:
            m = load("scratch" if arm == "random" else "adapt", seed, arm == "random")
            H, V, *_ = hidden(m, "train")
            h, y, x, base = hidden(m, "test")
            sd = H.std((0, 1)) + 1e-6
            X = standard(H, H.mean((0, 1)), sd)
            u = (
                np.linalg.solve(X.T @ X + np.eye(24), X.T @ (V[:, 2] - V[:, 2].mean()))
                / sd
            )
            for action in ["edit", "clamp", "full"]:
                if arm == "random" and action != "edit":
                    continue
                z = x.clone()
                if action != "edit":
                    z[:, 5, 0 if action == "full" else 32 :] += 0.3
                if action == "edit":
                    state = torch.FloatTensor(h[:, 31] + 0.05 * u / (u @ u))[None]
                    q = m.blocks(m.lift(z[:, :, 32:]).transpose(1, 2), state)[0]
                    pred = m.read(q.transpose(1, 2)).squeeze(1)
                else:
                    pred = m(z)[:, 32:]
                change = pred.numpy() * 30 - 65 - base[:, 32:]
                v = metrics(change, truth)
                e, l, b = ci(
                    (err(change, truth) - err(0, truth)).reshape(24, 4).mean(1)
                )
                results.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        action=action,
                        mV=v["mV"],
                        relative=v["relative"],
                        cos=(truth * change).sum()
                        / np.linalg.norm(change)
                        / np.linalg.norm(truth),
                        delta=e,
                        low=l,
                        high=b,
                    )
                )
write("edit_control", results)
