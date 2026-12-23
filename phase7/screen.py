from common import R, P, seeds, np, metrics, write, mean


def load(folder, name, key="a"):
    return np.stack(
        [np.load(R / f"{folder}/models/{name}-{s}.npz")[key] for s in seeds]
    )


def archive(folder, name, n):
    ds = [dict(np.load(R / f"{folder}/data/{name}-{i:04}.npz")) for i in range(n)]
    return {k: np.stack([d[k] for d in ds]) for k in ds[0]}


def spread(a):
    return np.sqrt((a.astype(float).var(0)).reshape(a.shape[1], -1).mean(1))


def errors(a, y):
    return np.sqrt(((a - y) ** 2).mean(-1)).mean(0).reshape(len(y), -1).mean(1)


def cutoff(v, b):
    return np.sort(v[b])[int(b.sum() * 0.1)] if b.any() else np.quantile(v, 0.9)


def screen(v, b, c):
    f = v >= c
    return dict(
        cut=c,
        n=len(b),
        bad=b.sum(),
        caught=(b & f).sum(),
        miss=(b & ~f).sum(),
        false_alarm=(~b & f).sum(),
        all_flag_false=(~b).sum(),
    )


def result(name, a, y):
    assert a.shape == (3, *y.shape)
    c = float((P / "cutoff.txt").read_text())
    return dict(
        case=name,
        **mean([metrics(v, y) for v in a]),
        **screen(spread(a), errors(a, y) > 10, c),
    )


if __name__ == "__main__":
    d = archive("stress-v1", "cal16", 32)
    v = []
    b = []
    for k in [0.25, 0.5, 1.0, 2.0, 4.0]:
        a = load("stress-v1", f"cal-16-{k}-frozen")
        v.extend(spread(a))
        b.extend(errors(a, d[str(k)]) > 10)
    v = np.array(v)
    b = np.array(b)
    c = cutoff(v, b)
    (P / "cutoff.txt").write_text(str(c) + "\n")
    write("calibration", [screen(v, b, c)])
