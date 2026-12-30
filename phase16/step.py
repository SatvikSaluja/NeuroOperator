from external import mu
from dad import Policy
from library import *
from metrics import write
from intervals import ci
from copy import deepcopy
import torch as t, csv


def one(seed):
    f = C / f"step-{seed}.npz"
    if f.exists():
        return np.load(f)["delta"]
    net = Policy("dad")
    net.load_state_dict(
        t.load(C / f"dad-{seed}-dad.pt", map_location="cpu", weights_only=True)
    )
    t.manual_seed(16642)
    batches = [(t.randn(64, 512, 2, 2), t.randn(64, 8)) for _ in range(32)]
    t.manual_seed(seed + 16000)
    out = []
    start = time.perf_counter()
    for theta, eps in batches:
        guard()
        m = deepcopy(net)
        opt = t.optim.Adam(m.parameters(), lr=0.0001)
        prior = t.randn_like(theta)
        with t.no_grad():
            h = t.zeros(64, 16)
            ll = 0
            weight = 0
            tokens = []
            for j in range(4):
                x = m.dec(h)
                v = mu(theta, x)
                y = v[:, 0] + 0.5 * eps[:, j]
                weight = weight - 2 * (mu(prior, x) - y[:, None]).square()
                ll = ll - 2 * (v - y[:, None]).square()
                tokens.append(t.cat([x, y[:, None]], 1))
                h = h + m.enc(tokens[-1])
        for _ in range(8):
            idx = t.multinomial(weight.softmax(1), 32, replacement=True)
            draws = prior[t.arange(64)[:, None], idx]
            h = sum(m.enc(v) for v in tokens)
            q = 0
            for j in range(4):
                x = m.dec(h)
                v = mu(draws, x)
                y = v[:, 0] + 0.5 * t.randn(64)
                q = q - 2 * (v - y[:, None]).square()
                h = h + m.enc(t.cat([x, y[:, None]], 1))
            loss = (t.logsumexp(q, 1) - q[:, 0]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with t.no_grad():
            h = sum(m.enc(v) for v in tokens)
            for j in range(4, 8):
                x = m.dec(h)
                v = mu(theta, x)
                y = v[:, 0] + 0.5 * eps[:, j]
                ll = ll - 2 * (v - y[:, None]).square()
                h = h + m.enc(t.cat([x, y[:, None]], 1))
            out.append(np.log(512) + ll[:, 0] - t.logsumexp(ll, 1))
    score = t.cat(out).numpy()
    delta = score - np.load(C / f"dad-{seed}-dad.npz")["score"]
    save(f, score=score, delta=delta, seconds=time.perf_counter() - start)
    return delta


with open(P / "gate.csv") as g:
    gate = next(csv.DictReader(g))
if float(gate["lo"]) <= 0:
    print("DAD reference gate failed")
    sys.exit()
x = np.stack([one(s) for s in [11, 29, 67]])
write(P / "step.csv", [dict(zip(["delta", "lo", "hi"], ci(x.mean(0))))])
