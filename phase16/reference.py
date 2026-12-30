from library import *
import torch

torch.set_num_threads(1)
f = C / "JADAI/checkpoints/location-finding/lf-q30.ckpt"


class Stub:
    def __setstate__(self, state):
        self.__dict__.update(state)


def load():
    with torch.serialization.safe_globals(
        [(Stub, k) for k in torch.serialization.get_unsafe_globals_in_checkpoint(f)]
    ):
        return torch.load(f, weights_only=True, map_location="cpu")


if __name__ == "__main__":
    m = load()
    print(m.sim_kwargs, m.hist_kwargs, m.pol_kwargs)
    print(m._modules["policy_network"]._modules.keys())


def state(obj, path=""):
    out = {
        path + k: v
        for k, v in {**obj._parameters, **obj._buffers}.items()
        if v is not None
    }
    for k, v in obj._modules.items():
        if v is not None:
            out.update(state(v, path + k + "."))
    return out


def networks():
    import subprocess

    assert (
        subprocess.check_output(["git", "hash-object", str(f)], text=True).strip()
        == "91c3d806b41467247f165d22a9ad3de15d45edb5"
    )
    m = load()
    nn = torch.nn
    assert m.sim_kwargs == dict(
        d=2, k=2, a=1, b=0.1, m=0.0001, sigma=0.5, prior="normal"
    )

    # Preserve exact activation name without unpickling third-party code.
    class Name:
        def __setstate__(self, state):
            self.__dict__.update(state)

    names = torch.serialization.get_unsafe_globals_in_checkpoint(f)
    with torch.serialization.safe_globals([(type(k, (Name,), {}), k) for k in names]):
        act = (
            torch.load(f, weights_only=True, map_location="cpu")
            .pol_kwargs["activation"]
            .__name__.split(".")[-1]
        )
    assert act in ["GELU", "SiLU", "ReLU", "Mish"]
    policy = nn.Sequential(
        *[
            nn.Sequential(
                nn.Linear(128 if j else 64, 128), getattr(nn, act)(), nn.LayerNorm(128)
            )
            for j in range(4)
        ],
        nn.Linear(128, 2),
    )
    policy.load_state_dict(state(m._modules["policy_network"]))
    history = nn.Module()
    history.register_parameter("pos_embed", nn.Parameter(torch.zeros(30, 64)))
    history.register_buffer("causal_mask", torch.triu(torch.ones(30, 30), 1).bool())
    history.input_proj = nn.Sequential(nn.Linear(4, 64))
    history.output_projector = nn.Linear(64, 64)
    history.transformer = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(64, 2, 256, 0.0, batch_first=True, norm_first=False),
        4,
    )
    history.load_state_dict(state(m._modules["history_encoder"]))
    return history.eval(), policy.eval()
