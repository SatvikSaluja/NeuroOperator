"""Causal component models, with a separate whole-network comparator."""

import time

from base import T, cfg, guard, kernel, log, np, path, root, save, sys
from fit import features, models, nn, torch
from train2 import model

from evaluate import crossings


def read(split, n=16):
    records = []
    size = cfg["splits"]["general" if split == "l5" else split]
    for i in range(size):
        with np.load(path(split + str(n), i)) as f:
            records.append(dict(f))
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def pack(x, p, dtype=torch.float32):
    b, n = x.shape[:2]
    return features(x.reshape(-1, 3, T), p.reshape(-1, 4), dtype=dtype).reshape(
        b, n, 8, T
    )


def incoming(y, m, delay=4, noise=None):
    events = np.zeros((*y.shape[:2], 2, T))
    s = crossings(y).astype(float)
    if noise is not None:
        b, j, t = np.nonzero(s)
        shift = noise.choice([-1, 0, 1], size=len(t), p=[0.2, 0.6, 0.2])
        s.fill(0)
        np.add.at(s, (b, j, np.clip(t + shift, 0, T - 1)), 1.0)
    for j in range(2):
        events[:, :, j, delay:] = m[:, j::2].transpose(0, 2, 1) @ s[:, j::2, :-delay]
    return events


def imposed(x, p, y, m, delay=4, noise=None, dtype=torch.float32):
    r = x.copy()
    r[:, :, 1:] += incoming(y, m, delay, noise)
    return pack(r, p, dtype)


def component(ms, z):
    b, n = z.shape[:2]
    return torch.stack(
        [
            net(z[:, j::2].reshape(-1, 8, T)).reshape(b, n // 2, T)
            for j, net in enumerate(ms)
        ],
        2,
    ).reshape(b, n, T)


@torch.no_grad()
def rollout(ms, z, p, m, delay=4, check=False):
    b, n = z.shape[:2]
    h = [None, None]
    a = z.clone()
    v = torch.empty((b, n, T), dtype=z.dtype)
    impulses = torch.tensor(
        np.stack([kernel(np.eye(T)[j]) for j in range(delay)]), dtype=z.dtype
    )
    mat = torch.as_tensor(m, dtype=z.dtype)
    gains = torch.as_tensor(p[:, :, :2] * 50, dtype=z.dtype)
    for t in range(0, T, delay):
        for j, net in enumerate(ms):
            u = a[:, j::2, :, t : t + delay].reshape(-1, 8, delay)
            q, h[j] = net.blocks(net.lift(u).transpose(1, 2), h[j])
            v[:, j::2, t : t + delay] = (
                net.read(q.transpose(1, 2)).reshape(b, -1, delay) * 30 - 65
            )
        if t + delay >= T:
            break
        now = v[:, :, t : t + delay]
        prev = torch.cat(
            [
                v[:, :, t - 1 : t] if t else torch.full_like(now[:, :, :1], -65),
                now[:, :, :-1],
            ],
            2,
        )
        s = ((now >= 0) & (prev < 0)).to(z.dtype)
        for j in range(2):
            w = mat[:, j::2].transpose(1, 2) @ s[:, j::2]
            a[:, :, 1 + j, t + delay :] += (w * gains[:, :, j, None]) @ impulses[
                :, : T - t - delay
            ]
    if check:
        replay = component(ms, a) * 30 - 65
        np.testing.assert_allclose(replay.numpy(), v.numpy(), atol=1e-6, rtol=0)
        np.testing.assert_array_equal(crossings(replay.numpy()), crossings(v.numpy()))
    return v.numpy()


class Circuit(nn.Module):
    """Train from scratch on joint voltages. Delayed sender states, no teacher forcing."""

    def __init__(self):
        super().__init__()
        self.lift = nn.Linear(9, 32)
        self.first = nn.GRU(32, 32, batch_first=True)
        self.send = nn.Linear(32, 6)
        self.second = nn.GRU(44, 32, batch_first=True)
        self.read = nn.Linear(32, 1)

    def forward(self, z, m):
        b, n = z.shape[:2]
        cell = (torch.arange(n) % 2).to(z.dtype)[None, :, None, None].expand(b, n, 1, T)
        x = torch.cat([z, cell], 2).transpose(2, 3).reshape(-1, T, 9)
        h = self.first(self.lift(x))[0]
        u = self.send(h).reshape(b, n, T * 6)
        msg = []
        for j in range(2):
            v = (m[:, j::2].transpose(1, 2) @ u[:, j::2]) * 50
            msg.append(
                torch.nn.functional.pad(v.reshape(-1, T, 6)[:, :-4], (0, 0, 4, 0))
            )
        return self.read(self.second(torch.cat([h, *msg], 2))[0]).reshape(b, n, T)


def init(arm, s):
    if arm == "direct":
        return Circuit()
    ms = nn.ModuleList([model(j, "original", s) for j in range(2)])
    for j, net in enumerate(ms):
        net.load_state_dict(
            torch.load(root / f"long-v2/models/{j}-{s}-9216.pt", weights_only=True)[
                "weights"
            ]
        )
    return ms


def get(arm, s):
    net = init(arm, s)
    if arm != "frozen":
        state = torch.load(models / f"{arm}-{s}.pt", weights_only=True)
        assert state["done"]
        net.load_state_dict(state["weights"])
    return net.double().eval()


def train(arm, s):
    f = models / f"{arm}-{s}.pt"
    ck = torch.load(f, weights_only=True) if f.exists() else None
    if ck and ck["done"]:
        return
    d = read("train")
    torch.manual_seed(s)
    net = init(arm, s).train()
    direct = arm == "direct"
    lr = 0.003 if direct else 0.00015
    epochs = 48 if direct else cfg.get("adapt_epochs", 8)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    z = pack(d["x"], d["p"])
    hist = []
    elapsed = 0.0
    if ck:
        opt.load_state_dict(ck["opt"])
        net.load_state_dict(ck["weights"])
        hist = ck["history"]
        elapsed = ck["seconds"]
    for epoch in range(len(hist), epochs):
        guard()
        rng = np.random.default_rng([s, epoch])
        now = time.perf_counter()
        order = rng.permutation(len(z))
        opt.param_groups[0]["lr"] = float(
            lr * (0.1 + 0.45 * (1 + np.cos(np.pi * epoch / epochs)))
        )
        losses = []
        for ids in order.reshape(-1, 8):
            hi = ((ids + epoch) % 2 == 1) & (arm != "weak")
            target = np.where(hi[:, None, None], d["4.0"][ids], d["1.0"][ids])
            matrix = np.where(hi[:, None, None], d["4.0_m"][ids], d["1.0_m"][ids])
            opt.zero_grad()
            if direct:
                pred = net(z[ids], torch.tensor(matrix, dtype=z.dtype))
            else:
                events = (
                    rollout(net, z[ids], d["p"][ids], matrix)
                    if arm == "rollout"
                    else target
                )
                inp = imposed(
                    d["x"][ids],
                    d["p"][ids],
                    events,
                    matrix,
                    noise=rng if arm == "jitter" else None,
                )
                pred = component(net, inp)
            loss = (
                (pred - torch.tensor((target + 65) / 30, dtype=z.dtype)).square().mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.item())
        elapsed += time.perf_counter() - now
        hist.append(float(30 * np.sqrt(np.mean(losses))))
        save(
            f,
            lambda w: torch.save(
                dict(
                    done=epoch + 1 == epochs,
                    weights=net.state_dict(),
                    opt=opt.state_dict(),
                    seconds=elapsed,
                    history=hist,
                ),
                w,
            ),
        )
    log(
        "trained",
        arm=arm,
        seed=s,
        seconds=elapsed,
        parameters=sum(p.numel() for p in net.parameters()),
    )
    print(arm, s, elapsed, hist[-1], flush=True)


if __name__ == "__main__":
    for arm in sys.argv[2:]:
        for s in cfg["seeds"]:
            train(arm, s)
