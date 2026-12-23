from shared import *
from torch.nn import functional as F

arms = [
    "frozen",
    "n4",
    "n16",
    "n32",
    "adapt",
    "aux",
    "dend",
    "soma",
    "time",
    "count",
    "oracle",
    "scratch",
    "wide",
    "short",
    "mixed",
    "tag",
]


def dataset(layer="L5", split="train"):
    d = stack(layer + split, 64 if split == "train" else 24)
    x = np.vstack(d["x"])
    p = d["p"].repeat(4, 0)
    y = np.vstack(d["y"])
    z = np.vstack(d["z"]) if layer == "L5" else np.zeros((len(y), 4, 128))
    return (
        features(x, p),
        torch.FloatTensor((y + 65) / 30),
        torch.FloatTensor((z[:, 0] + 65) / 30),
        torch.full((len(y),), int(layer == "L5"), dtype=torch.long),
    )


def load(arm, s, init=False):
    torch.manual_seed(s)
    w = 48 if arm == "wide" else 24
    net = Net("gru", w)
    if arm not in ["scratch", "wide", "short", "reset_scratch"]:
        net.load_state_dict(
            torch.load(R / f"long-v2/models/0-{s}-9216.pt", weights_only=True)[
                "weights"
            ]
        )
    net.extra = nn.Linear(1, w, bias=False)
    nn.init.zeros_(net.extra.weight)
    net.aux = nn.Linear(w, 1)
    net.tag = nn.Embedding(2, w)
    nn.init.zeros_(net.tag.weight)
    if arm != "frozen" and not init:
        net.load_state_dict(
            torch.load(C / f"cell{arm}{s}.pt", weights_only=True)["state"]
        )
    return net


def forward(m, arm, data):
    x, y, d, typ = data
    u = m.lift(x).transpose(1, 2)
    if arm == "tag":
        u = u + m.tag(typ)[:, None]
    if arm in ["dend", "soma", "oracle"]:
        h = (y >= 65 / 30).float()
        if arm == "oracle":
            r = h * (1 - F.pad(h[:, :-1], (1, 0)))
        else:
            r = F.avg_pool1d(F.pad((d if arm == "dend" else y)[:, None], (4, 0)), 4, 1)[
                :, 0, :-1
            ]
        u = u + m.extra(r[:, :, None])
    state = None
    seq = []
    for a in u.split(32 if arm in ("short", "reset", "reset_scratch") else 128, 1):
        q, state = m.blocks(a, state)
        state = None if arm in ("reset", "reset_scratch") else state.detach()
        seq.append(q)
    z = torch.cat(seq, 1)
    return m.read(z.transpose(1, 2)).squeeze(1), z


def events(v):
    h = torch.sigmoid((v * 30 - 65) / 4)
    return h * (1 - F.pad(h[:, :-1], (1, 0)))


def fit(arm, s, data):
    f = C / f"cell{arm}{s}.pt"
    m = load(arm, s, True)
    opt = torch.optim.Adam(m.parameters(), lr=0.002)
    start = 0
    hist = []
    elapsed = 0
    if f.exists():
        ck = torch.load(f, weights_only=True)
        start = ck["step"]
        hist = ck["hist"]
        elapsed = ck["seconds"]
        m.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
    n = {"n4": 16, "n16": 64, "n32": 128}.get(arm, len(data[0]))
    t = time.perf_counter()
    for j in range(start, 200):
        if j % 50 == 0:
            check()
        idx = np.random.default_rng([s, j]).integers(n, size=16)
        batch = [a[idx] for a in data]
        y = batch[1]
        a, z = forward(m, arm, batch)
        loss = F.mse_loss(a, y)
        if arm in ("latency", "joint"):
            firing = y >= 65 / 30
            has = firing.any(1)
            if has.any():
                target = (firing[has].int().argmax(1) + 1) / 128
                survival = torch.cumprod(torch.sigmoid((65 - 30 * a[has]) / 4), 1)
                expected = (1 + survival[:, :-1].sum(1)) / 128
                loss = loss + F.mse_loss(expected, target)
            if arm == "joint":
                loss = loss + 0.02 * (events(a) - events(y)).sum(1).square().mean()
        if arm == "aux":
            loss = loss + 0.2 * F.mse_loss(m.aux(z).squeeze(-1), batch[2])
        if arm in ["time", "count"]:
            diff = events(a) - events(y)
            loss = loss + 0.2 * F.avg_pool1d(diff[:, None], 5, 1, 2).square().mean()
            if arm == "count":
                loss = loss + 0.02 * diff.sum(1).square().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        hist.append(loss.item())
        if (j + 1) % 50 == 0:
            save(
                f,
                lambda f: torch.save(
                    dict(
                        state=m.state_dict(),
                        step=j + 1,
                        opt=opt.state_dict(),
                        hist=hist,
                        seconds=elapsed + time.perf_counter() - t,
                    ),
                    f,
                ),
            )


if __name__ == "__main__":
    train = dataset()
    for arm in arms[1:]:
        if arm == "mixed":
            mixed = [torch.cat(u) for u in zip(train, dataset("L2"))]
        for s in seeds:
            fit(arm, s, mixed if arm in ("mixed", "tag") else train)
        print(arm, flush=True)
