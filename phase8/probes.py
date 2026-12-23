from cell import *

labels = [
    "AMPA_gain",
    "GABA_gain",
    "Na_gain",
    "K_gain",
    "since",
    "Ca",
    "AMPA_g",
    "GABA_g",
]
rows = []
edits = []


@torch.no_grad()
def hidden(m, split):
    data = dataset("L5", split)
    d = stack("L5" + split, 64 if split == "train" else 24)
    a, h = forward(m, "adapt", data)
    y = np.vstack(d["y"])
    times = np.arange(128) + 1
    since = (times - np.maximum.accumulate(spikes(y) * times, axis=1)) * 0.5
    target = np.concatenate(
        [
            np.broadcast_to(d["p"].repeat(4, 0)[:, None], (len(y), 128, 4)),
            since[:, :, None],
            np.vstack(d["z"])[:, 1:].transpose(0, 2, 1),
        ],
        2,
    )
    return h.numpy(), target.reshape(-1, 8), data[0], a.numpy() * 30 - 65


def standard(h, mu, sd):
    return (h.reshape(-1, 24).astype(float) - mu) / sd


if __name__ == "__main__":
    for s in seeds:
        for arm in ["adapt", "random", "shuffle"]:
            m = load("scratch" if arm == "random" else "adapt", s, arm == "random")
            tr, v, _, _ = hidden(m, "train")
            h, y, x, base = hidden(m, "test")
            mu = tr.mean((0, 1))
            sd = tr.std((0, 1)) + 1e-6
            X = standard(tr, mu, sd)
            T = standard(h, mu, sd)
            if arm == "shuffle":
                v = np.random.default_rng(s).permutation(v)
            W = np.linalg.solve(X.T @ X + np.eye(24), X.T @ (v - v.mean(0)))
            pred = T @ W + v.mean(0)
            r = 1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
            for k, b in zip(labels, r):
                rows.append(dict(seed=s, arm=arm, target=k, R2=b))
            if arm != "adapt":
                continue
            d = stack("L5test", 24)
            truth = np.vstack(d["edited"])[:, 32:] - np.vstack(d["y"])[:, 32:]
            u = m.lift(x[:, :, 32:]).transpose(1, 2)
            direction = W[:, 2] / sd
            delta = 0.05 * direction / (direction @ direction)
            z = torch.FloatTensor(h[:, 31] + delta)[None]
            out = (
                m.read(m.blocks(u, z)[0].transpose(1, 2)).squeeze(1).detach().numpy()
                * 30
                - 65
            )
            change = out - base[:, 32:]
            cos = (change * truth).sum() / (
                np.linalg.norm(change) * np.linalg.norm(truth)
            )
            diff = (err(change, truth) - err(0, truth)).reshape(24, 4).mean(1)
            e, l, b = ci(diff)
            edits.append(
                dict(
                    seed=s,
                    cosine=cos,
                    mV=metrics(change, truth)["mV"],
                    relative=metrics(change, truth)["relative"],
                    edited_F1=score(out, np.vstack(d["edited"])[:, 32:])["F1"],
                    baseline=err(0, truth).mean(),
                    delta=e,
                    low=l,
                    high=b,
                )
            )
    write("probes", rows)
    write("edits", edits)
