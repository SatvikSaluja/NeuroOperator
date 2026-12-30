"""Native-grid trajectories. No interpolation or reset between drive segments."""

from library import *
from common import train, protocol, anchor
from metrics import write, metrics
from systems import cases


def generate_traces():
    sys.path.insert(0, "phase14/fitting")
    from physical import Cell

    cell = Cell()
    a, e, indices = train(10)
    original = np.load("phase15/cache/hnn-train.npz")["y"]
    for i in range(128):
        for dt in [0.5, 0.25]:
            f = C / f"continuous-{i}-{dt}.npz"
            if f.exists():
                continue
            guard()
            cell.sim.steps = round(dt / 0.025)
            x = protocol(dt, 256)[indices[i] : indices[i] + 1]
            y = np.stack(
                [cell.solve(p, x)[0] for p in (a[i], a[i] + e[i], a[i] - e[i])]
            )
            if dt == 0.5:
                np.testing.assert_allclose(y[:, :128], original[i], rtol=0, atol=1e-5)
            save(f, y=y)
        print(i, flush=True)


def fit_and_test(mode, seed, band=False):
    from models import t, Model, tensor, nn

    prefix = "band" if band else "continuous"
    out = P / f"{prefix}-{mode}-{seed}.csv"
    if out.exists():
        return
    guard()
    a, e, idx = train(10)
    p = tensor(np.stack([a, a + e, a - e], 1)[:128])
    Y = {
        dt: tensor(
            np.stack([np.load(C / f"continuous-{i}-{dt}.npz")["y"] for i in range(128)])
        )
        for dt in [0.5, 0.25]
    }
    X = {dt: tensor(protocol(dt, 256)[idx[:128]]) for dt in Y}
    ref = Y[0.5][:, :, :128]
    mu, sd = ref.mean(), ref.std()
    denom = ((ref[:, 1] - ref[:, 2]) / sd).square().mean().clamp_min(1e-12)
    t.manual_seed(seed)
    m = Model(10, "secant")

    if band and mode in ("scaled", "both"):
        from band_layers import set_grid

        set_grid(m)

    def wrap(module, args):
        z = args[0].clone()
        block = t.floor(z[:, :, -1])
        z[:, :, -1] %= 1
        if band and mode in ("clock", "both"):
            z[:, :, -1] += 1 - t.exp(-block)
        return (z,)

    m.enc.register_forward_pre_hook(wrap)
    if mode == "mixed" and band:
        prefix = "continuous"
    f = C / f"{prefix}-{mode}-{seed}.pt"
    if band and mode == "mixed":
        assert f.exists()
    if not f.exists():
        start = time.process_time()
        opt = t.optim.Adam(m.parameters(), lr=0.003)
        scheduler = t.optim.lr_scheduler.CosineAnnealingLR(opt, 600)
        history = []
        for j in range(600):
            if not j % 20:
                guard()
            b = t.randint(128, (8,))
            dt = 0.25 if mode == "grids" and j % 2 else 0.5
            H = 64 if mode == "single" else [64, 128, 256][j % 3]
            L = round(H / dt)
            pred = m(
                p[b].reshape(-1, 10), X[dt][b, :L].repeat_interleave(3, 0), dt
            ).reshape(8, 3, L)
            err = pred - (Y[dt][b, :, :L] - mu) / sd
            loss = (
                err.square().mean()
                + 0.25 * (err[:, 1] - err[:, 2]).square().mean() / denom
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            history.append(loss.item())
        t.save(
            dict(model=m.state_dict(), loss=history, cpu=time.process_time() - start),
            f.with_suffix(".tmp"),
        )
        f.with_suffix(".tmp").replace(f)
    ck = t.load(f, weights_only=True)
    m.load_state_dict(ck["model"])
    m.eval()
    rows = []
    with t.no_grad():
        for i, dt, H in cases():
            if not 1000 <= i < 1004:
                continue
            guard()
            z = np.load(f"phase15/cache/hnn-{i}-{dt}-{H}.npz")
            u, _ = anchor(i, 10)
            h = 0.001 * np.eye(10)
            q = tensor(np.vstack([u, u + h, u - h]).repeat(5, 0))
            x = tensor(np.tile(protocol(dt, H)[1:], (21, 1)))
            y = (m(q, x, dt) * sd + mu).numpy().reshape(21, 5, -1)
            J = ((y[1:11] - y[11:]) / 0.002).transpose(1, 2, 0)
            r = z["J"][1:]
            diagnostics = {}
            if band:

                def variation(v):
                    blocks = v.reshape(5, H // 64, -1).astype(float)
                    return np.sqrt(
                        ((blocks - blocks.mean(axis=1, keepdims=True)) ** 2).mean()
                    )

                diagnostics = dict(
                    floor=variation(z["y"][1:]), variation=variation(y[0])
                )
                if dt == 0.5 and mode in ("mixed", "scaled"):
                    assert diagnostics["variation"] < 0.01
            rows.append(
                dict(
                    mode=mode,
                    seed=seed,
                    i=i,
                    dt=dt,
                    H=H,
                    cpu=ck["cpu"],
                    jac=np.linalg.norm(J - r) / np.linalg.norm(r),
                    **metrics(z["y"][1:], y[0], dt, True),
                    **diagnostics,
                )
            )
    write(out, rows)


if __name__ == "__main__":
    for mode in ["single", "mixed", "grids"]:
        for s in [11, 29, 67]:
            fit_and_test(mode, s)
    import pandas as pd

    df = pd.concat([pd.read_csv(f) for f in P.glob("continuous-*-*.csv")])
    assert len(df) == 9 * 32
    df.groupby(["mode", "dt", "H"])[
        ["rmse", "rel", "jac", "f1_1", "f1_0.5", "cpu"]
    ].mean().to_csv(P / "continuous.csv")
