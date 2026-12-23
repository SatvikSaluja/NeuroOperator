from network import *
from base import kernel
from scipy.special import softmax
from itertools import product

D = stack("inverse16-", 6)
grid = np.array(list(product(np.linspace(0.85, 1.15, 5), repeat=2)))
labels = ["E", "I", "both"]
masks = np.array([[1, 0] * 8, [0, 1] * 8, [1, 1] * 8], bool)


def differentiable(net, z, G, mat):
    # Causal 4-bin blocks. Carry pending inputs as differentiable tensors.
    b, n = z.shape[:2]
    state = [None, None]
    prev = G.new_full((b, n, 1), -65)
    buf = z[:, :, 1:3] * G[:, None, :, None]
    out = []
    for t in range(0, 128, 4):
        u = torch.cat(
            (
                z[:, :, :1, t : t + 4],
                buf[..., :4],
                (G[:, None, :, None] - 1).expand(-1, n, -1, 4) * 6,
                z[:, :, 5:, t : t + 4],
            ),
            2,
        )
        vs = []
        for j, m in enumerate(net):
            h, state[j] = m.blocks(
                m.lift(u[:, j::2].reshape(-1, 8, 4)).transpose(1, 2), state[j]
            )
            vs.append(m.read(h.transpose(1, 2)).reshape(b, n // 2, 4) * 30 - 65)
        v = torch.stack(vs, 2).reshape(b, n, 4)
        out.append(v)
        old = torch.cat([prev, v[:, :, :-1]], 2)
        prev = v[:, :, -1:]
        smooth = (v / 4).sigmoid() * (-old / 4).sigmoid()
        event = ((v >= 0) & (old < 0)).double() + (smooth - smooth.detach())
        w = torch.stack(
            [mat[:, j::2].transpose(1, 2) @ event[:, j::2] for j in range(2)], 2
        )
        buf = buf[..., 4:] + ((w * G[:, None, :, None]) * 50) @ imp[:, : 124 - t]
    return torch.cat(out, -1)


def scores(bank):
    losses = (
        (bank[:, :, None, :, ::4] - D["obs"][:, None, None]) ** 2
        * masks[None, None, :, :, None]
    ).sum((-1, -2)) / 8
    posterior = softmax(-losses, axis=1)
    return grid[losses.argmin(1)], posterior


def fit(s):
    f = C / f"inverse-est{s}.npz"
    if f.exists():
        return
    net = model("frozen", s).requires_grad_(False)
    rep = lambda k: np.repeat(D[k], 25, axis=0)
    p = rep("p")
    p[:, :, :2] = np.tile(grid, (6, 1))[:, None]
    bank = forecast(net, rep("x"), p, rep("m")).reshape(6, 25, 16, 128)
    est, post = scores(bank)
    p = D["p"].copy()
    p[:, :, :2] = 1
    z = pack(D["x"], p, torch.float64).repeat_interleave(3, 0)
    mat = torch.tensor(D["m"]).repeat_interleave(3, 0)
    mask = torch.tensor(masks).repeat(6, 1)
    obs = torch.tensor(D["obs"]).repeat_interleave(3, 0)
    G = nn.Parameter(torch.tensor(est.reshape(-1, 2)))
    opt = torch.optim.Adam([G], lr=0.01)
    trace = []
    best = G.detach().clone()
    best_loss = torch.full((18,), torch.inf, dtype=torch.float64)
    for it in range(31):
        check()
        v = differentiable(net, z, G, mat)
        loss = ((v[:, :, ::4] - obs) ** 2 * mask[:, :, None]).mean((1, 2))
        if it == 0:
            pp = D["p"].repeat(3, 0)
            pp[:, :, :2] = G.detach().numpy()[:, None]
            np.testing.assert_allclose(
                v.detach().numpy(),
                forecast(net, D["x"].repeat(3, 0), pp, mat.numpy()),
                atol=1e-6,
                rtol=0,
            )
        with torch.no_grad():
            ix = loss < best_loss
            best[ix] = G[ix]
            best_loss[ix] = loss[ix]
        trace.append(loss.detach().numpy())
        if it == 30:
            break
        opt.zero_grad()
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_([G], 1, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            G.clamp_(0.85, 1.15)
    save(
        f,
        lambda w: np.savez(
            w,
            map=est,
            post=post,
            bank=bank,
            refined=best.numpy().reshape(6, 3, 2),
            trace=trace,
        ),
    )
    print(s, flush=True)


def report():
    rows = []
    sol, post = scores(D["bank"])
    for i in range(6):
        true = D["p"][i, 0, :2]
        for j, label in enumerate(labels):
            for s in [0, *seeds]:
                if s:
                    r = np.load(C / f"inverse-est{s}.npz")
                for arm in ["grid", "refined"] if s else ["center", "solver"]:
                    v = {"center": np.ones(2), "solver": sol[i, j]}.get(arm)
                    if v is None:
                        v = r["map" if arm == "grid" else "refined"][i, j]
                    if arm == "refined":
                        y = np.load(C / f"replay{i}-{s}.npz")["a"][j]
                    else:
                        y = D["bank"][i, np.argmin(((grid - v) ** 2).sum(-1))]
                    widths = []
                    for k in range(2):
                        if arm in ["grid", "solver"]:
                            probs = (
                                (r["post"] if s else post)[i, :, j]
                                .reshape(5, 5)
                                .sum(1 - k)
                            )
                            widths.append(
                                np.diff(
                                    np.searchsorted(probs.cumsum(), [0.025, 0.975])
                                )[0]
                                * 0.075
                            )
                        else:
                            widths.append(np.nan)
                    rows.append(
                        dict(
                            case=i,
                            obs=label,
                            arm=arm,
                            seed=s,
                            trueE=true[0],
                            trueI=true[1],
                            fitE=v[0],
                            fitI=v[1],
                            maeE=abs(v[0] - true[0]),
                            maeI=abs(v[1] - true[1]),
                            widthE=widths[0],
                            widthI=widths[1],
                            **score(y, D["y"][i]),
                        )
                    )
    write("inverse", rows)
    out = []
    for label in labels:
        for arm in ["center", "solver", "grid", "refined"]:

            def values(a, key):
                return np.array(
                    [
                        np.mean(
                            [
                                r[key]
                                for r in rows
                                if r["case"] == i
                                and r["arm"] == a
                                and r["obs"] == label
                            ]
                        )
                        for i in range(6)
                    ]
                )

            for k in ["maeE", "maeI", "mV", "relative", "widthE", "widthI"]:
                x = values(arm, k)
                if np.isnan(x).all():
                    continue
                effect, l, h = ci(x - values("solver", k))
                out.append(
                    dict(
                        obs=label,
                        arm=arm,
                        metric=k,
                        value=x.mean(),
                        vs_solver=effect,
                        low=l,
                        high=h,
                    )
                )
    write("recover", out)


if sys.argv[2] == "fit":
    imp = torch.tensor(np.stack([kernel(np.eye(128)[i]) for i in range(4)]))
    for s in seeds:
        fit(s)
else:
    report()
