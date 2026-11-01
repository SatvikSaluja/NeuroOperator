"""Predict the risk of a numerical error without a second solve or reference labels.

HistGradientBoosting is fitted on the 2048 existing paired training rows only.
Fitted scores are used for conformal scaling, screening and a costed retry.
"""

import time
from functools import lru_cache
import numpy as np
from common import MODELS, LOG, path, lock, log, atomic
from adapt_data import file
from hybrid import guard

RISK = ["F10", "Fvar", "mid8", "p54"]


def risk_features(z):
    v = z["volt"].astype(float)
    a = z["activity"].astype(float)
    d = z["cell"].astype(float)
    p = z["p"]
    static = [*p[:4], p[5]]
    t = z["events"]
    e = t[t > 0]
    static.extend([np.min(e), np.max(e), np.std(t[:24]), np.std(t[24:45])])
    counts = z["counts"]
    for ix in (slice(0, 3), slice(3, 12), slice(12, 15), slice(15, 24)):
        u = v[ix]
        du = np.diff(u, axis=-1)
        top = (du[:, :-1] > 0) & (du[:, 1:] <= 0)
        peaks = u[:, 1:-1][top]
        b = a[ix].mean((0, 1))
        static.extend(
            [
                counts[ix].mean(),
                counts[ix].std(),
                counts[ix].min(),
                counts[ix].max(),
                *b,
                abs(du).mean(),
                abs(du).max(),
                (u > 0).mean(),
                u.std(0).mean(),
                np.min(abs(peaks), initial=100.0),
                np.max(peaks[peaks < 0], initial=-100.0),
                np.min(peaks[peaks >= 0], initial=100.0),
                np.sum(abs(peaks) < 15),
                np.sum(abs(peaks) < 30),
            ]
        )
        for win in (u[:, 60:200], u[:, 200:]):
            static.extend(
                [
                    np.max(win, axis=1).min(),
                    (win > -30).mean(),
                    np.max(np.abs(np.diff(win.mean(0)))),
                ]
            )
    for x in [d[0].sum(0), d[1].sum(0), d.sum((0, 1))]:
        static.extend(
            [
                x.std(),
                x.max(),
                x.min(),
                np.abs(np.diff(x)).max(),
                np.abs(np.diff(x, 2)).mean(),
                x[:200].std(),
                x[200:].std(),
                np.argmax(abs(x)),
            ]
        )
    return np.asarray(static, float)


def dest(name):
    return MODELS / f"risk_{name}.joblib"


@lru_cache(maxsize=4)
def restore(name):
    import joblib

    return joblib.load(dest(name))


def risk_score(name, z):
    features = np.stack([risk_features(q) for q in z])
    return np.exp(restore(name).predict(features))


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    import joblib

    deadline = time.monotonic() + 2200
    summary = {}
    for name in RISK[::-1]:
        while not file("train", 2047, name).exists():
            time.sleep(15)
            guard(deadline)
        guard(deadline)
        for split, count in [("train", 2048), ("val", 128)]:
            h = []
            y = []
            for i in range(count):
                with (
                    np.load(file(split, i, name)) as z,
                    np.load(path(split, i, 40)) as r,
                ):
                    h.append(risk_features(z))
                    y.append(abs((z["y"] - r["y"]).sum(0)).max())
            h = np.stack(h)
            if split == "train" and not dest(name).exists():
                tic = time.perf_counter()
                model = HistGradientBoostingRegressor(
                    loss="squared_error",
                    learning_rate=0.07,
                    max_iter=100,
                    max_depth=3,
                    min_samples_leaf=25,
                    l2_regularization=1.0,
                    early_stopping=False,
                    random_state=224,
                )
                model.fit(h, np.log(np.maximum(y, 1.0e-10)))
                joblib.dump(model, dest(name).with_suffix(".tmp"))
                dest(name).with_suffix(".tmp").replace(dest(name))
                log(
                    "risk_fit",
                    model=name,
                    count=len(y),
                    seconds=time.perf_counter() - tic,
                )
            if split == "val":
                from scipy.stats import spearmanr

                scores = np.exp(restore(name).predict(h))
                result = dict(
                    spearman=float(spearmanr(scores, y).statistic),
                    threshold90=float(np.quantile(scores, 0.9)),
                    threshold80=float(np.quantile(scores, 0.8)),
                )
                summary[name] = result
                print(name, result, flush=True)
        atomic(LOG / "risk_fit.json", summary)


if __name__ == "__main__":
    with lock("risk"):
        main()
