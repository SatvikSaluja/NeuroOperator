from base import cfg, guard, np, save, sys
from stress_model import component, get, imposed, models, pack, read, rollout, torch

from evaluate import crossings


@torch.no_grad()
def evaluate(split, arms):
    sizes = [16, 32, 64, 128] if split == "size" else [16]
    for n in sizes:
        d = read(split, n)
        x, p = d["x"], d["p"]
        z = pack(x, p, torch.float64)
        for key in [k for k in d if k + "_m" in d]:
            m = d[key + "_m"]
            delay = {"short": 2, "long": 8}.get(key, 4)
            y = d[key]
            for arm in arms:
                for s in cfg["seeds"]:
                    guard()
                    f = models / f"{split}-{n}-{key}-{arm}-{s}.npz"
                    if not f.exists():
                        net = get(arm, s)
                        if arm == "direct":
                            a = (net(z, torch.as_tensor(m)) * 30 - 65).numpy()
                        else:
                            a = rollout(net, z, p, m, delay, True)
                            # Independent convolution of events derived from the model's own crossings.
                            v = (
                                component(
                                    net, imposed(x, p, a, m, delay, dtype=z.dtype)
                                )
                                * 30
                                - 65
                            ).numpy()
                            np.testing.assert_array_equal(crossings(v), crossings(a))
                            np.testing.assert_allclose(v, a, atol=1e-6, rtol=0)
                        if split == "test" and arm == "frozen":
                            forced = (
                                component(
                                    net, imposed(x, p, y, m, delay, dtype=z.dtype)
                                )
                                * 30
                                - 65
                            ).numpy()
                        else:
                            forced = []
                        save(f, lambda w: np.savez_compressed(w, a=a, forced=forced))
                print(split, n, key, arm, flush=True)


if __name__ == "__main__":
    for split in sys.argv[2].split(","):
        evaluate(split, sys.argv[3:])
