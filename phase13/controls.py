from bench import *
import train as tr, stats12 as st
from train import torch, nn, F


class Causal(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv1d(32, 32, 3, dilation=2**i) for i in range(7)
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = x + F.gelu(layer(F.pad(x, (2 ** (i + 1), 0))))
        return x


class Fourier(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(15, 15, 16, dtype=torch.cfloat) / 4)
        self.mix = nn.Conv1d(15, 15, 1)

    def forward(self, x):
        z = torch.fft.rfft(x)[:, :, :16]
        r = torch.einsum("bim,iom->bom", z, self.w)
        return F.gelu(self.mix(x) + torch.fft.irfft(r, n=x.size(-1)))


class Control(nn.Module):
    def __init__(self, name):
        super().__init__()
        w = 32 if name == "tcn" else 15
        core = Causal() if w == 32 else nn.Sequential(*(Fourier() for _ in range(3)))
        self.net = nn.Sequential(
            nn.Conv1d(12 if w == 32 else 48, w, 1),
            core,
            nn.Conv1d(w, 32, 1),
            nn.GELU(),
            nn.Conv1d(32, 1, 1),
        )

    def forward(self, x):
        if self.net[0].in_channels == 48:
            parts = [x]
            for a, k in [(x[:, :1], 2), (x[:, 3:7], 4)]:
                for j in range(k):
                    phase = (np.pi * 2**j) * a * x[:, 7:8]
                    parts.extend([phase.sin(), phase.cos()])
            x = torch.cat(parts, 1)
        return self.net(x).squeeze(1)


if __name__ != "__main__":
    pass
elif "ARM" in os.environ:
    assert (
        abs(
            sum(
                p.numel() * (2 if p.is_complex() else 1)
                for p in Control(os.environ["ARM"]).parameters()
            )
            / 24725
            - 1
        )
        < 0.1
    )
    tr.Net = Control
    tr.C = C
    z = np.load("phase12/fit_inputs.npz")
    x, y, v, b = [torch.from_numpy(z[k]) for k in ("x", "y", "vx", "b")]
    tr.fit(
        int(os.environ["SEED"]), os.environ["ARM"], 512, 30000, 30000, (x, y), (v, b)
    )
else:
    st.P = P
    d = [data(t, 128) for t in range(3)]
    x = torch.cat([features(u, q, t) for t, (u, q, _) in enumerate(d)])
    y = np.vstack([z[2] for z in d])
    ids = np.tile(np.arange(128).repeat(4), 3)
    z = np.load(P / "synthetic.npz")
    basket = [dict(zip("xpy", v)) for v in zip(*(z[k + "3"] for k in "xpy"))]
    chirp = [np.load(C / f"chirp-{i}.npz") for i in range(914000, 914032)]

    def extra(z, t):
        u = np.stack([q["x"] for q in z]).reshape(-1, 3, 128)
        p = np.repeat([q["p"] for q in z], len(u) // len(z), axis=0)
        return features(u, p, t)

    x = torch.cat([x, extra(basket, 3), extra(chirp, 2)])
    y = np.vstack(
        [
            y,
            np.vstack([q["y"] for q in basket])[:, 7::8],
            np.stack([q["y"] for q in chirp]),
        ]
    )
    ids = np.r_[ids, np.arange(24).repeat(4), np.arange(32)]
    arms = {}
    pairs = []
    rows = []
    for a in ["gru", "tcn", "fno"]:
        for s in (11, 29, 67):
            if a == "gru":
                m = model(s)
                seconds = float(z[f"{s}_seconds"])
            else:
                m = Control(a)
                j, w, _, seconds, _ = torch.load(
                    C / f"{a}-{s}-512-30000.pt", weights_only=False
                )
                assert j == 30000
                m.load_state_dict(w)
            v = tr.predict(m.eval(), x).numpy() * 30 - 65
            if a == "gru":
                np.testing.assert_allclose(v[:1536], z[f"{s}_pred"], atol=1e-4)
            times = []
            for _ in range(10):
                start = time.perf_counter()
                tr.predict(m, x[:1536])
                times.append((time.perf_counter() - start) / 1536)
            for sub, sl in [
                ("all", slice(1536)),
                ("L5", slice(1024, 1536)),
                ("basket", slice(1536, 1632)),
                ("chirp", slice(1632, None)),
            ]:
                name = a + sub
                r = st.stats(v[sl], y[sl], ids[sl])
                arms.setdefault(name, []).append(r)
                if a != "gru" and s == 11:
                    pairs.append(("gru" + sub, name))
                rows.append(
                    dict(
                        model=name,
                        seed=s,
                        fit_s=seconds,
                        infer_s=np.median(times),
                        params=sum(
                            p.numel() * (2 if p.is_complex() else 1)
                            for p in m.parameters()
                        ),
                        **dict(zip(st.keys, st.estimates([r])[0])),
                    )
                )
    st.save("control_seeds.csv", rows)
    st.summarize("controls", arms, pairs)
