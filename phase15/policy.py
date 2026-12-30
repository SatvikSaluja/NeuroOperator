"""Discrete one-step policy controls. Fit exclusively on independent local simulations."""

from models import *


def noise(name):
    return 1.0 if name in ["hh", "hnn"] else 0.02


def mlp(n, m):
    return nn.Sequential(nn.Linear(n, 32), nn.Tanh(), nn.Linear(32, m))


def fitpolicy(name, mode, seed):
    file = C / f"{name}-{mode}-{seed}.policy"
    d = dims[name]
    t.manual_seed(seed)
    model = nn.ModuleList([mlp(128 + d, 5), mlp(128 * 2 + d + 5, d * 2)])
    if file.exists():
        z = t.load(file, weights_only=True)
        model.load_state_dict(z["model"])
        return model.eval(), z
    guard()
    start = time.monotonic()
    rows = [dict(np.load(C / f"policy-{name}-{i}.npz")) for i in range(64)]
    a, y, J = [tensor(np.stack([z[k] for z in rows])) for k in ["a", "y", "J"]]
    mu, sd = y.mean(), y.std()
    A = J * 0.025 / noise(name)
    B = A[:, 0].double()
    chol = t.linalg.cholesky(t.eye(d) + B.mT @ B)
    # Posterior alternatives conditional on initial observation in prior SD units.
    inv = t.linalg.inv(chol.mT)
    gain = (inv @ inv.mT @ B.mT).float()
    opt = t.optim.Adam(model.parameters(), lr=0.003)
    losses = []
    for j in range(600):
        if j % 50 == 0:
            guard()
        k = t.randint(64, (32,))
        z = t.randn(32, d, 1)
        u = (A[k] @ z[:, None]).squeeze(-1) + t.randn(32, 6, 128)
        v = (y[k] + noise(name) * u - mu) / sd
        history = t.cat([v[:, 0], a[k]], 1)
        pi = model[0](history).softmax(1)
        if mode == "contrast":
            alts = gain[k] @ u[:, 0, :, None] + inv[k].float() @ t.randn(32, d, 15)
            err = A[k, 1:] @ t.cat([z, alts], 2)[:, None] - u[:, 1:, :, None]
            logp = -0.5 * err.square().sum(2)
            utility = logp[:, :, 0] - t.logsumexp(logp, 2) + np.log(16)
        else:
            post = model[1](
                t.cat(
                    [
                        history[:, None].expand(-1, 5, -1),
                        v[:, 1:],
                        t.eye(5).expand(32, -1, -1),
                    ],
                    2,
                )
            )
            mean, log = post.chunk(2, 2)
            log = log.clamp(-5, 3)
            utility = (-log - 0.5 * ((z.mT - mean) * (-log).exp()).square()).sum(2)
        loss = -(pi * utility).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all()
    state = dict(
        model=model.state_dict(),
        mu=mu,
        sd=sd,
        seconds=time.monotonic() - start,
        history=losses,
    )
    t.save(state, file.with_suffix(".saving"))
    file.with_suffix(".saving").replace(file)
    print(file, losses[-1], flush=True)
    return model.eval(), state


@t.no_grad()
def choose(group, a, initial):
    vals = []
    for m, z in group:
        h = t.cat([(tensor(initial) - z["mu"]) / z["sd"], tensor(a)])
        vals.append(m[0](h).softmax(0))
    return int(t.stack(vals).mean(0).argmax()) + 1


@t.no_grad()
def infer(group, a, initial, k, extra):
    vals = []
    for m, z in group:
        h = t.cat(
            [
                (tensor(initial) - z["mu"]) / z["sd"],
                tensor(a),
                (tensor(extra) - z["mu"]) / z["sd"],
                t.eye(5)[k - 1],
            ]
        )
        vals.append(m[1](h).chunk(2)[0])
    return a + 0.025 * t.stack(vals).mean(0).numpy()


if __name__ == "__main__":
    for system in sys.argv[1:]:
        for mode in ["contrast", "joint"]:
            for seed in seeds:
                fitpolicy(system, mode, seed)
