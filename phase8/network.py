from shared import *
from stress_model import get, pack, rollout, component, imposed


def model(arm, s):
    if arm == "frozen":
        return get("frozen", s)
    net = get("frozen", s)
    if arm == "direct":
        from stress_model import Circuit

        net = Circuit().double()
    path = (
        C / f"penalty{s}.pt"
        if arm == "penalty"
        else R / f"stress-v1/models/{arm}-{s}.pt"
    )
    net.load_state_dict(torch.load(path, weights_only=True)["weights"])
    return net.eval()


def forecast(net, x, p, m, d=4):
    return rollout(net, pack(x, p, torch.float64), p, m, d)
