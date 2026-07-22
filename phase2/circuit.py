"""Small Jones circuit. One file per simulation for restartability."""

import hnn_core as h
import numpy as np


def network(a, b, mu, dist, seed, double=0):
    n = h.jones_2009_model(mesh_shape=(3, 3))
    rows = []
    for c in n.connectivity:
        key = (c["src_type"], c["target_type"], c["receptor"])
        if key == ("L5_basket", "L5_pyramidal", "gabaa"):
            c["nc_dict"]["A_weight"] *= b
        rows.append((*key, c["nc_dict"]["A_weight"], c["nc_dict"]["A_delay"]))
    assert sum(r[:3] == ("L5_basket", "L5_pyramidal", "gabaa") for r in rows) == 1
    cells = ["L2_basket", "L2_pyramidal", "L5_pyramidal", "L5_basket"]

    def weights(v):
        return dict(zip(cells, v))

    for i in range(1 + int(double)):
        n.add_evoked_drive(
            "prox" + str(i),
            mu=mu + i * 8,
            sigma=2.47,
            numspikes=1,
            location="proximal",
            weights_ampa=weights(a * np.array([0.08831, 0.01525, 0.00865, 0.19934])),
            synaptic_delays=weights([0.1, 0.1, 1.0, 1.0]),
            event_seed=int(seed) + i * 1000,
        )
    n.add_evoked_drive(
        "dist",
        mu=dist,
        sigma=3.85,
        numspikes=1,
        location="distal",
        weights_ampa=weights([0.006562, 0.000007, 0.1423]),
        weights_nmda=weights([0.019482, 0.004317, 0.080074]),
        event_seed=int(seed) + 500,
    )
    assert all(c["probability"] == 1 for c in n.connectivity)
    return n
