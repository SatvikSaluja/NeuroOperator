"""Offline A10 training fixture on synthetic HH only. See README.md."""

from settings import RESULTS, BUILD
from posterior import calculate, experiment, save, valid
import json
import numpy as np
import torch as t
from directional import Net, law, crps
from demo_features import engineering, events, f1
from data import design, hh

t.manual_seed(731143)
t.use_deterministic_algorithms(True)
rng = np.random.default_rng(731143)


def data(seed, count, start):
    for i, (_, y, amp, *_) in enumerate(hh(seed, count)):
        x, loc, *_ = design(y, amp, "drop30", start + i)
        hidden = np.ones(len(y), dtype=bool)
        hidden[loc] = False
        corrupt = y.copy()
        corrupt[hidden] = np.nan
        np.testing.assert_array_equal(x, design(corrupt, amp, "drop30", start + i)[0])
        yield (*map(t.from_numpy, engineering(x)), t.tensor(y, dtype=t.float32), hidden)


def fit(name):
    batches = []
    for x, b, s, y, h in data(731141, 32, 731150):
        j = rng.choice(np.flatnonzero(h), 256, replace=False)
        batches.append([v[j] for v in (x, b, s, y)])
    x, b, s, y = [t.cat(v) for v in zip(*batches)]
    net = Net(name, 73)
    opt = t.optim.AdamW(net.parameters(), lr=0.003)
    scheduler = t.optim.lr_scheduler.CosineAnnealingLR(opt, 300, eta_min=0.00015)
    for _ in range(300):
        j = rng.integers(len(y), size=256)
        mu, sd = law(net, x[j], b[j], s[j])
        e = mu - y[j]
        loss = (crps(e, sd) * (1 + 0.15 / (s[j] + 0.1)) + 0.002 * e.square()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
    return net.eval()


@t.no_grad()
def evaluate(model):
    values = []
    for x, b, s, y, h in data(731142, 8, 731182):
        mu, sd = law(model, x, b, s)
        assert t.isfinite(mu).all() and t.isfinite(sd).all() and (sd > 0).all()
        assert (mu[~h] - y[~h]).abs().max() < 1e-4
        r = {"crps": float(crps(mu[h] - y[h], sd[h]).mean())}
        for k, v in [("A10", mu), ("linear", b)]:
            e = (v - y).numpy()[h]
            r[k + "_rmse"] = float(np.sqrt((e**2).mean()))
            r[k + "_center"] = float(e.std() / max(y.numpy()[h].std(), 1e-10))
            a, c = events(y.numpy()), events(v.numpy())
            r[k + "_defined"] = int(bool(len(a) + len(c)))
            for tol in (25, 50):
                r[k + "_f1_" + str(tol)] = float(f1(a, c, tol))
        values.append(r)
    return {k: float(np.nanmean([row[k] for row in values])) for k in values[0]}


model = fit("A10")
result = evaluate(model)

reference = RESULTS / "demo.json"
if not reference.exists():
    raise FileNotFoundError(reference)
else:
    saved = json.loads(reference.read_text())
    assert saved.keys() == result.keys()
    for key, v in saved.items():
        np.testing.assert_allclose(result[key], v, atol=1e-5, rtol=1e-5)
print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))

bank = experiment()
ids = np.arange(8)
# A separate point network uses the same labeled training traces and optimizer budget.
point = fit("point")
logp = calculate(ids, [[model], [point]], bank)
if np.allclose(logp[:, :, 1], logp[:, :, 2]):
    raise ValueError("Network predictions unexpectedly identical")
with t.no_grad():
    assert Net("spectral", 73)(t.zeros(129, 73)).shape == (129, 2)
batch = BUILD / "test.npz"
save(batch, ids, "fixture", logp)
assert not valid(batch, ids, "different configuration")
assert not valid(batch, ids[::-1], "fixture")
try:
    save(batch, ids, "fixture", logp[:, :, :, :-1])
except ValueError:
    assert valid(batch, ids, "fixture")
else:
    raise AssertionError("Malformed likelihood replaced a valid file")
batch.write_bytes(b"incomplete")
assert not valid(batch, ids, "fixture")
print("Two distinct models, spectral forward pass and cache checks passed")
