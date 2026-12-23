import torch
import torch.nn as nn
import torch.nn.functional as F
from base import T, cfg, guard, kernel, load, log, np, run, save, time

models = run / "models"
models.mkdir(exist_ok=True)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def features(x, p, dtype=torch.float32):
    # Known inputs only. Unit-peak double exponential receptor kernel.
    g = np.stack([[kernel(row) for row in u[1:]] for u in x])
    return torch.tensor(
        np.concatenate(
            [
                x[:, :1],
                g * p[:, :2, None] * 50,
                (p[:, :, None] - 1) * 6 * np.ones((1, 1, T)),
                np.broadcast_to(np.linspace(0, 1, T), (len(x), 1, T)),
            ],
            1,
        ),
        dtype=dtype,
    )


class Fourier(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.spec = nn.Parameter(torch.randn(w, w, 20, 2) / (2 * w) ** 0.5)
        self.local = nn.Conv1d(w, w, 1)

    def forward(self, x):
        z = torch.fft.rfft(x)
        u = torch.einsum("bim,iom->bom", z[:, :, :20], torch.view_as_complex(self.spec))
        return F.gelu(
            self.local(x)
            + torch.fft.irfft(F.pad(u, (0, z.shape[-1] - 20)), n=x.shape[-1])
        )


class Net(nn.Module):
    def __init__(self, a, w):
        super().__init__()
        self.a = a
        self.lift = nn.Conv1d(8, w, 1)
        self.read = nn.Conv1d(w, 1, 1)
        if a == "fno":
            self.blocks = nn.Sequential(*(Fourier(w) for _ in range(3)))
        if a == "tcn":
            self.blocks = nn.ModuleList(
                [nn.Conv1d(w, w, 3, dilation=2**j) for j in range(6)]
            )
        if a == "deep":
            self.branch = nn.Sequential(
                nn.Linear(8 * T, 4 * w), nn.GELU(), nn.Linear(4 * w, w)
            )
            self.trunk = nn.Sequential(
                nn.Linear(33, 2 * w), nn.GELU(), nn.Linear(2 * w, w)
            )
            t = torch.linspace(0, 1, T)[:, None]
            v = t * torch.arange(1, 17) * np.pi
            self.register_buffer("coords", torch.cat([t, v.sin(), v.cos()], 1))
            del self.lift, self.read
        if a == "gru":
            self.blocks = nn.GRU(w, w, batch_first=True)

    def forward(self, x):
        if self.a == "deep":
            return self.branch(x.flatten(1)) @ self.trunk(self.coords).T
        z = self.lift(x)
        if self.a == "tcn":
            for j, b in enumerate(self.blocks):
                z = z + F.gelu(b(F.pad(z, (2 * (2**j), 0))))
        if self.a == "gru":
            z = self.blocks(z.transpose(1, 2))[0].transpose(1, 2)
        if self.a == "fno":
            z = self.blocks(z)
        return self.read(z).squeeze(1)


def plan():
    for c in range(2):
        for seed in cfg["seeds"]:
            for a in cfg["models"]:
                yield (c, a, seed, cfg["width"], cfg["splits"]["train"], "all")
        if "fno" not in cfg["models"] or not cfg.get("ablations", True):
            continue
        for n in [64, 128, 256]:
            if n < cfg["splits"]["train"]:
                yield (c, "fno", cfg["seeds"][0], cfg["width"], n, "all")
        for w in [12, 48]:
            yield (c, "fno", cfg["seeds"][0], w, cfg["splits"]["train"], "all")
        for tag in ["steps", "no_noise", "no_syn", "derivative"]:
            yield (c, "fno", cfg["seeds"][0], cfg["width"], cfg["splits"]["train"], tag)


def file(q):
    return models / ("-".join(map(str, q)) + ".pt")


def restore(q):
    s = torch.load(file(q), weights_only=True)
    assert s["epoch"] == cfg["epochs"]
    m = Net(q[1], q[3])
    m.load_state_dict(s["best"])
    return m.eval()


def eligible(k, tag):
    return {"steps": k == 0, "no_noise": k != 2, "no_syn": k != 3}.get(tag, k >= 0)


def fit(q, tr, va):
    import copy

    c, a, seed, w, n, tag = q
    f = file(q)
    s = torch.load(f, weights_only=True) if f.exists() else {}
    if s.get("epoch") == cfg["epochs"]:
        return
    guard()
    torch.manual_seed(seed)
    start = time.perf_counter()
    m = Net(a, w)
    o = torch.optim.AdamW(m.parameters(), lr=0.003)

    def take(d, n):
        i = np.where(eligible(d["kind"][:, c], tag))[0][:n]
        return (
            features(d["x"][i, c], d["p"][i, c]),
            torch.tensor((d["y"][i, c] + 65) / 30, dtype=torch.float32),
            i,
        )

    x, y, ix = take(tr, n)
    v, t, _ = take(va, len(va["p"]))
    # Pair finite perturbations only within training data.
    if tag == "derivative":
        plus, minus, delta = [tr[k][ix, c] for k in ("plus", "minus", "delta")]
        xp, xm = [features(tr["x"][ix, c], tr["p"][ix, c] + d) for d in (delta, -delta)]
        dy = torch.tensor((plus - minus) / 30, dtype=torch.float32)
    if s:
        m.load_state_dict(s["state"])
        o.load_state_dict(s["opt"])
        torch.set_rng_state(s["rng"])
    else:
        s = dict(
            epoch=0,
            best_loss=1e9,
            history=[],
            seconds=0.0,
            config=q,
            n=len(x),
            params=sum(z.numel() for z in m.parameters()),
        )
    elapsed = s["seconds"]
    for epoch in range(s["epoch"], cfg["epochs"]):
        guard()
        for g in o.param_groups:
            g["lr"] = float(
                0.0002 + 0.0028 * (1 + np.cos(np.pi * epoch / cfg["epochs"])) / 2
            )
        for j in torch.randperm(len(x)).split(cfg["batch"]):
            o.zero_grad()
            pred = m(x[j])
            loss = (pred - y[j]).square().mean()
            if tag == "derivative":
                loss = loss + 0.5 * ((m(xp[j]) - m(xm[j])) - dy[j]).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            o.step()
        with torch.no_grad():
            val = (m(v) - t).square().mean().item()
        s["history"].append(val)
        if val < s["best_loss"]:
            s.update(
                best=copy.deepcopy(m.state_dict()), best_loss=val, best_epoch=epoch + 1
            )
        if (epoch + 1) % 5 == 0 or epoch + 1 == cfg["epochs"]:
            s.update(
                epoch=epoch + 1,
                seconds=elapsed + time.perf_counter() - start,
                state=m.state_dict(),
                opt=o.state_dict(),
                rng=torch.get_rng_state(),
            )
            save(f, lambda h: torch.save(s, h))
    log("trained", trial=f.stem, seconds=s["seconds"], validation=s["best_loss"])
    print(
        f.stem, round(s["seconds"], 1), round(s["best_loss"] ** 0.5 * 30, 2), flush=True
    )


def main():
    tr = load("train")
    va = load("validation")
    jobs = list(plan())
    jobs.sort(
        key=lambda q: (
            q[-1] != "all",
            q[4] != cfg["splits"]["train"],
            q[3] != cfg["width"],
            cfg["seeds"].index(q[2]),
            q[1] == "gru",
        )
    )
    for q in jobs:
        if q[-1] == "derivative" and "plus" not in tr:
            tr.update(load("deriv"))
        fit(q, tr, va)


if __name__ == "__main__":
    main()
