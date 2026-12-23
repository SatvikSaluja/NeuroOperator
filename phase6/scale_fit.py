"""Match updates exactly by repeating the smaller schedule pool before shuffling."""

from base import cfg, load, np, sys
from feedback_train import optimize


def train(size):
    assert size in [384, 1536]
    cfg["splits"]["pair"] = size
    d = load("pair")
    ix = np.tile(np.arange(size), 1536 // size)
    x, p, y, z, t = [d[k][ix] for k in ("x", "p", "solo", "standard_in", "standard")]
    assert len(ix) == 1536 and np.unique(ix).size == size
    for s in cfg["seeds"]:
        optimize(s, dict(p=p), [(f"matched{size}", x + z, t), (f"solo{size}", x, y)])


if __name__ == "__main__":
    train(int(sys.argv[2]))
