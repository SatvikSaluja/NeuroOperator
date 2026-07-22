import numpy as np
from eval2 import configs, seeds, summary, write
from events import events
from study import arrays, ck, encode, out, predict, read

from evaluate import ci, metrics


def impulse(x):
    # Causal 36 ms finite impulse response and bilinear gain modulation.
    x = x.numpy()
    v = np.lib.stride_tricks.sliding_window_view(
        np.pad(x[:, :-2], ((0, 0), (0, 0), (35, 0))), 36, axis=2
    )
    v = v.transpose(0, 2, 1, 3).reshape(len(x), 80, -1)
    return np.concatenate(
        [
            np.ones((*v.shape[:2], 1)),
            v,
            v * x[:, -2, 0, None, None],
            v * x[:, -1, 0, None, None],
        ],
        2,
    )


def ridge():
    p, y = arrays("B", 1024)
    z = encode(p, "pop")
    gram = target = 0
    for i in range(0, len(p), 32):
        x = impulse(z[i : i + 32])
        m = x.reshape(-1, x.shape[-1]).astype(float)
        gram += m.T @ m
        target += m.T @ y[i : i + 32, :, ::2].transpose(0, 2, 1).reshape(-1, 2)
    rows = []
    vp, vy = read("val")
    vx = impulse(encode(vp, "pop"))
    for alpha in (1, 100, 1000):
        w = np.linalg.solve(gram + alpha * np.eye(len(gram)), target)
        rows.append(
            (
                metrics((vx @ w).transpose(0, 2, 1), vy[:, :, ::2])["rel"].mean(),
                alpha,
                w,
            )
        )
    val, alpha, w = min(rows, key=lambda t: t[0])
    print("impulse alpha,val", alpha, val)
    np.save(ck / "impulse.npy", w)
    p, y = read("test")
    return summary(
        "test",
        "impulse",
        (impulse(encode(p, "pop")) @ w).transpose(0, 2, 1),
        y[:, :, ::2],
    )


def main():
    from align import Aligned

    rows = [ridge()]
    p, y = read("Atest")
    a = Aligned(*arrays("A", 512), length=0.06)
    rows.append(summary("test", "aligned", a(p)[:, :, ::2], y[:, :, ::2]))
    rows.append(
        summary(
            "test", "longA", predict("A-nom-fourier-512-long-80", p)[0], y[:, :, ::2]
        )
    )
    write("baselines.csv", rows)
    # Shuffle one group of offsets. Nominal schedule and gains do not change.
    p, y = read("test")
    e = np.stack([events(v) for v in p])
    offsets = e[:, :45] - np.repeat(p[:, [2, 3]], [24, 21], axis=1)
    q = predict(configs["B"], p, seeds, e).mean(0)
    loss = metrics(q, y[:, :, ::2])["rel"]
    rows = []
    for g, (l, r) in enumerate(
        [(0, 3), (3, 12), (12, 15), (15, 24), (24, 27), (27, 36), (36, 45)]
    ):
        delta = []
        for j in [1, 7, 19]:
            u = e.copy()
            u[:, l:r] += np.roll(offsets[:, l:r], j, axis=0) - offsets[:, l:r]
            pred = predict(configs["B"], p, seeds, u).mean(0)
            delta.append(metrics(pred, y[:, :, ::2])["rel"] - loss)
        diff = np.mean(delta, 0)
        lo, hi = ci(diff)
        rows.append({"group": g, "delta": diff.mean(), "lo": lo, "hi": hi})
    write("importance.csv", rows)
    posts = np.load(out / "posterior.npz")
    for m in ["old", "A", "B", "C"]:
        a = posts[m + "loss"] - posts["hnnloss"]
        print(m, "excess parameter MAE", a.mean(), ci(a))


if __name__ == "__main__":
    main()
