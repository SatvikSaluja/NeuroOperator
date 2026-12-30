from reference import networks
from library import *
from metrics import write
from intervals import ci
import torch as t


def mu(theta, x):
    return (
        0.1
        + (0.0001 + (x[:, None, None] - theta).square().sum(-1)).reciprocal().sum(-1)
    ).log()


@t.no_grad()
def benchmark():
    guard()
    hist, policy = networks()
    t.manual_seed(16642)
    rows = []
    for i in range(32):
        guard()
        f = C / f"jadai{i}.npz"
        theta = t.randn(64, 512, 2, 2)
        eps = t.randn(64, 8)
        gen = t.Generator().manual_seed(16700 + i)
        eps = t.cat([eps, t.randn(64, 22, generator=gen)], 1)
        if not f.exists():
            h = t.zeros(64, 64)
            tokens = []
            ll = 0
            z = {}
            start = time.perf_counter()
            for j in range(30):
                x = policy(h)
                loc = mu(theta, x)
                y = loc[:, 0] + 0.5 * eps[:, j]
                ll = ll - 2 * (loc - y[:, None]).square()
                tokens.append(t.cat([x, y[:, None], t.full((64, 1), j / 29)], 1))
                inputs = hist.input_proj(t.stack(tokens, 1)) + hist.pos_embed[: j + 1]
                h = hist.output_projector(
                    hist.transformer(inputs, mask=hist.causal_mask[: j + 1, : j + 1])[
                        :, -1
                    ]
                )
                if j in [7, 29]:
                    z[str(j + 1)] = (
                        np.log(512) + ll[:, 0] - t.logsumexp(ll, 1)
                    ).numpy()
                    z["time" + str(j + 1)] = time.perf_counter() - start
            save(f, **z)
        rows.append(dict(np.load(f)))
    scores = []
    for j in ["8", "30"]:
        x = np.concatenate([z[j] for z in rows])
        m, l, h = ci(x)
        scores.append(
            dict(
                T=j,
                n=len(x),
                spce=m,
                lo=l,
                hi=h,
                replay_seconds=sum(float(z["time" + j]) for z in rows),
            )
        )
    write(P / "jadai.csv", scores)


if __name__ == "__main__":
    benchmark()
