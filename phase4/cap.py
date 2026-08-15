"""Doubled specific capacitance, all compartments, in isolation."""

from unittest.mock import patch

import sim


def altered(*p):
    n = original(*p)
    for v in n.cell_types.values():
        for sec in v["cell_object"].sections.values():
            sec._cm *= 2
    return n


if __name__ == "__main__":
    original = sim.network
    with patch.object(sim, "network", altered):
        for i, p in enumerate(sim.test[:12]):
            for tag in ["cap", "capswap"]:
                sim.run((tag, i, p, 0.05))
