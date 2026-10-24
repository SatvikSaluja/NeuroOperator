"""Only extend the prespecified transport head on replicated validation improvement."""

from time import monotonic
import torch
from common import LOG, MODELS, lock, atomic, log
from multitask import fit


def main():
    stop = monotonic() + 2350

    def read(a, s):
        p = MODELS / f"multitask-{a}-2048-2400-{s}.pt"
        r = torch.load(p, weights_only=True)
        assert r["step"] == 2400
        return r["best"]["rel"]

    reduction = [1 - read("transport-gated", s) / read("one", s) for s in [11, 29, 67]]
    decision = all(r > 0.03 for r in reduction)
    atomic(LOG / "transport_decision.json", dict(reduction=reduction, proceed=decision))
    print(reduction, decision, flush=True)
    if decision:
        for s in [11, 29, 67]:
            fit("transport-gated", s, 8192, 9600, stop)
    log("transport_test", go=decision, reductions=reduction)


if __name__ == "__main__":
    with lock("multitask"):
        main()
