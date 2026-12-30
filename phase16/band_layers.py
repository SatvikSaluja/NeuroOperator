"""Keep the frequency cutoff at 11 cycles per 64 ms without changing parameter count."""

from types import MethodType
from models import t, F


def scaled(self, x):
    n = x.shape[1]
    blocks = round(n * self.dt / 64)
    assert blocks >= 1 and n * self.dt == 64 * blocks
    freq = t.arange(11 * blocks + 1, device=x.device, dtype=x.dtype) / blocks
    low = freq.long()
    high = (low + 1).clamp_max(11)
    a = t.view_as_complex(self.a)
    weight = a[:, :, low] + (a[:, :, high] - a[:, :, low]) * (freq - low)
    z = t.fft.rfft(x, dim=1)[:, : len(freq)]
    z = t.einsum("bki,ijk->bkj", z, weight)
    return F.gelu(self.skip(x) + t.fft.irfft(z, n=n, dim=1))


def set_grid(m):
    def attach(mod, args):
        for layer in mod.op:
            layer.dt = args[2]

    m.register_forward_pre_hook(attach)
    with t.no_grad():
        fixture = t.linspace(-1, 1, 128 * 24).reshape(1, 128, 24)
        for layer in m.op:
            layer.dt = 0.5
            expected = layer(fixture)
            layer.forward = MethodType(scaled, layer)
            t.testing.assert_close(expected, layer(fixture), rtol=1e-6, atol=1e-6)
