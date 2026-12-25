import sys

sys.path.insert(0, "phase11")
from transfer import inputs, model, torch, F, guard
from matched import predict
from stats12 import *


def dataset(start, folder):
    rows = []
    for i in range(start, start + 64):
        with np.load(folder / f"alias-{i}.npz") as z:
            rows.append([z[k][1] if k != "p" else z[k] for k in ["x", "z", "p", "y"]])
    x, z, p, y = map(np.stack, zip(*rows))
    out = {"left": inputs(z, p, 2)}
    for mode in ["fractional", "linear", "nearest", "cubic"]:
        a = np.zeros_like(z)
        for i, c, t in zip(*np.nonzero(x)):
            q = t / 8
            j = t // 8
            r = q - j
            if mode == "fractional":
                a[i, c, j : j + 2] += x[i, c, t] * np.array([1 - r, r])
            elif mode == "nearest":
                a[i, c, int(q + 0.5)] += x[i, c, t]
            elif mode == "linear":
                a[i, c] += x[i, c, t] * np.maximum(1 - abs(np.arange(128) - q), 0)
            else:
                a[i, c, j - 1 : j + 3] += (
                    x[i, c, t]
                    * np.array(
                        [
                            (1 - r) ** 3,
                            4 - 6 * r * r + 3 * r**3,
                            1 + 3 * r + 3 * r * r - 3 * r**3,
                            r**3,
                        ]
                    )
                    / 6
                )
        np.testing.assert_allclose(a.sum(-1), z.sum(-1))
        out[mode] = inputs(a, p, 2)
    assert torch.equal(out["linear"], out["fractional"])
    return out, y


train, t = dataset(66000, C)
val, y = dataset(64000, Path("phase11/cache"))
models = {}
for seed in [11, 29, 67]:
    for arm in ["frozen", "left", "fractional"]:
        m = model("wide")
        m.load_state_dict(
            torch.load(f"phase10/cache/matched/{seed}-wide.pt", weights_only=False)[2]
        )
        if arm != "frozen":
            opt = torch.optim.Adam(m.parameters())
            file = C / f"{arm}-{seed}.pt"
            start = 0
            if file.exists():
                start, w, o = torch.load(file, weights_only=False)
                m.load_state_dict(w)
                opt.load_state_dict(o)
            for j in range(start, 300):
                if j % 10 == 0:
                    guard()
                ix = np.random.default_rng([seed, j]).integers(64, size=16)
                opt.param_groups[0]["lr"] = float(
                    0.0001 + 0.00095 * (1 + np.cos(np.pi * j / 299))
                )
                loss = F.mse_loss(
                    m(train[arm][ix]), torch.FloatTensor((t[ix] + 65) / 30)
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
                opt.step()
                if (j + 1) % 100 == 0:
                    torch.save(
                        (j + 1, m.state_dict(), opt.state_dict()),
                        file.with_suffix(".tmp"),
                    )
                    file.with_suffix(".tmp").replace(file)
        for mode, x in val.items():
            if arm != "frozen" and mode not in ["left", "fractional"]:
                continue
            models.setdefault(arm + "-" + mode, []).append(
                stats(predict(m, x), y, np.arange(64))
            )
pairs = [
    ("frozen-fractional", "frozen-" + k) for k in ["left", "nearest", "linear", "cubic"]
]
a = summarize("events", models, pairs)


def gap(arm):
    return a[arm + "-left"] - a[arm + "-fractional"]


d = gap("fractional") - gap("left")
save(
    "interaction.csv",
    [
        dict(
            metric=k,
            change=v[0],
            low=np.quantile(v[1:], 0.025),
            high=np.quantile(v[1:], 0.975),
        )
        for k, v in zip(keys, d.T)
    ],
)
