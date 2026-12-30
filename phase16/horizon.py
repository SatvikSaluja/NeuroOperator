from library import *
from models import Model, t, nn, F, tensor, fit, train
from metrics import metrics, write
from systems import cases


def model(mode, s):
    if mode in ("native", "wrap", "blocks"):
        m, z = fit("hnn", "secant", s)
        return m, z["mu"], z["sd"]
    t.manual_seed(s)
    m = Model(10, "secant")
    f = C / f"{mode}-{s}.pt"
    p, e, idx = train(10)
    p = tensor(np.stack([p, p + e, p - e], 1))
    x = tensor(protocol()[idx])
    y = tensor(np.load("phase15/cache/hnn-train.npz")["y"])
    mu = y.mean()
    sd = y.std()
    y = (y - mu) / sd
    if mode == "zero":

        def hook(module, args):
            a = args[0].clone()
            a[:, :, -1] = 0
            return (a,)

        m.enc.register_forward_pre_hook(hook)
    if f.exists():
        m.load_state_dict(t.load(f, weights_only=True))
        return m.eval(), mu, sd
    opt = t.optim.Adam(m.parameters(), lr=0.003)
    sch = t.optim.lr_scheduler.CosineAnnealingLR(opt, 600)
    denom = (y[:, 1] - y[:, 2]).square().mean()
    for j in range(600):
        if j % 50 == 0:
            guard()
        b = t.randint(512, (32,))
        q = x[b].repeat_interleave(3, 0)
        r = y[b]
        dt = 0.5
        if mode == "grid":
            dt = (0.25, 0.5, 1.0)[j % 3]
            L = int(64 / dt)
            q = F.interpolate(q[:, None], L, mode="linear", align_corners=False)[:, 0]
            r = F.interpolate(r, L, mode="linear", align_corners=False)
        if mode == "double" and j % 2:
            q = q.repeat(1, 2)
            r = r.repeat(1, 1, 2)
        v = m(p[b].flatten(0, 1), q, dt).reshape_as(r) - r
        loss = v.square().mean() + 0.25 * (v[:, 1] - v[:, 2]).square().mean() / denom
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sch.step()
    t.save(m.state_dict(), f.with_suffix(".tmp"))
    f.with_suffix(".tmp").replace(f)
    return m.eval(), mu, sd


def run(mode, s):
    f = P / f"horizon-{mode}-{s}.csv"
    if f.exists():
        return
    m, mu, sd = model(mode, s)
    rows = []
    for i, dt, H in cases():
        if not 1000 <= i < 1004:
            continue
        guard()
        z = np.load(f"phase15/cache/hnn-{i}-{dt}-{H}.npz")
        a, _ = __import__("common").anchor(i, 10)
        h = 0.001 * np.eye(10)
        p = tensor(np.vstack([a, a + h, a - h]).repeat(5, 0))
        x = tensor(np.tile(protocol(dt, H)[1:], (21, 1)))

        def wrap(module, args):
            u = args[0].clone()
            u[:, :, -1] %= 1
            return (u,)

        with t.no_grad():
            if mode == "wrap":
                hook = m.enc.register_forward_pre_hook(wrap)
            if mode == "blocks":
                q = t.cat([m(p, block, dt) for block in x.split(round(64 / dt), 1)], 1)
            else:
                q = m(p, x, dt)
            if mode == "wrap":
                hook.remove()
            y = (q * sd + mu).numpy().reshape(21, 5, -1)
        J = ((y[1:11] - y[11:]) / 0.002).transpose(1, 2, 0)
        ref = z["J"][1:]
        rows.append(
            dict(
                mode=mode,
                seed=s,
                i=i,
                dt=dt,
                H=H,
                jac=np.linalg.norm(J - ref) / np.linalg.norm(ref),
                **metrics(z["y"][1:], y[0], dt, True),
            )
        )
    write(f, rows)


if __name__ == "__main__":
    for mode in ["native", "wrap", "blocks", "zero", "grid", "double"]:
        run(mode, int(sys.argv[1]))
