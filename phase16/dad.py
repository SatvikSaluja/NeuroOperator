from library import *
from metrics import write
from intervals import ci
import torch as t, resource
from torch import nn

t.set_num_threads(1)


class Policy(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.enc = nn.Sequential(nn.Linear(3, 256), nn.ReLU(), nn.Linear(256, 16))
        self.dec = nn.Linear(16, 2)
        self.static = nn.Parameter(t.randn(8, 2))

    def forward(self, B, L):
        theta = t.randn(B, L, 2, 2)
        eps = t.randn(B, 8)
        total = 0
        h = t.zeros(B, 16)
        for j in range(8):
            x = (
                self.dec(h)
                if self.mode == "dad"
                else self.static[j].expand(B, 2)
                if self.mode == "static"
                else t.randn(B, 2)
            )
            m = (
                0.1
                + (0.0001 + (x[:, None, None] - theta).square().sum(-1))
                .reciprocal()
                .sum(-1)
            ).log()
            y = m[:, 0] + 0.5 * eps[:, j]
            if self.mode == "dad":
                h = h + self.enc(t.cat([x, y[:, None]], 1))
            total = total - 2 * (y[:, None] - m).square()
        return np.log(L) + total[:, 0] - t.logsumexp(total, 1)


def run(mode, s):
    f = C / f"dad-{s}-{mode}.npz"
    if f.exists():
        return np.load(f)["score"]
    t.manual_seed(s)
    net = Policy(mode)
    opt = t.optim.Adam(net.parameters(), lr=0.001)
    start = time.perf_counter()
    if mode != "random":
        for j in range(2000):
            if j % 50 == 0:
                guard()
            loss = -net(64, 64).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    t.save(net.state_dict(), C / f"dad-{s}-{mode}.pt")
    stop = time.perf_counter()
    t.manual_seed(16642)
    with t.no_grad():
        q = t.cat([net(64, 512) for _ in range(32)]).numpy()
    assert np.isfinite(q).all()
    save(
        f,
        score=q,
        train=stop - start,
        eval=time.perf_counter() - stop,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(mode, s, q.mean(), flush=True)
    return q


if __name__=='__main__':
    rows = []
    
    r = {}
    for mode in ["static", "dad", "random"]:
        r[mode] = np.stack([run(mode, s) for s in [11, 29, 67]])
        for s, x in zip([11, 29, 67], r[mode]):
            z = np.load(C / f"dad-{s}-{mode}.npz")
            rows.append(
                dict(
                    mode=mode,
                    seed=s,
                    nats=x.mean(),
                    train_s=z["train"],
                    eval_s=z["eval"],
                    peak_kib=z["rss"],
                )
            )
    write(P / "dad.csv", rows)
    print(ci((r["dad"] - r["static"]).mean(0)))
    write(
        P / "gate.csv",
        [dict(zip(["delta", "lo", "hi"], ci((r["dad"] - r["static"]).mean(0))))],
    )
