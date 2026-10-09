"""Eliminate passive junctions and exact sister-subtree symmetries.

The reduction is valid for the exported morphology and contact pattern.
It would be invalid if any sister received a different potential input.
No reference trajectories are read to build this mesh.
"""

import numpy as np
from common import ROOT
from engine import anatomy


def packed():
    _, soma, order, a, edges = anatomy("full")
    a = a.copy()
    edges = edges.copy()
    keep = set(range(len(a)))
    topo = list(map(int, order))
    aliases = {}
    for g in range(24):
        if g % 12 < 3:
            continue
        ix = order[a[order, 0] == g]
        j = 7 if g < 12 else 9
        left, right = ix[j : j + 6], ix[j + 6 : j + 12]
        assert a[left[0], 1] == a[right[0], 1]
        for k, (p, q) in enumerate(zip(left, right)):
            if k:
                assert a[p, 1] == left[k - 1] and a[q, 1] == right[k - 1]
            np.testing.assert_array_equal(a[p, 2:], a[q, 2:])
            l = edges[:, 1] == p
            r = edges[:, 1] == q
            np.testing.assert_array_equal(
                np.delete(edges[l], 1, 1), np.delete(edges[r], 1, 1)
            )
            edges[r, 1] = p
            # Each "pair" has twice the axial conductance, ionic membrane
            # area, capacitance and number of synaptic contacts.
            a[p, 2] *= 2
            a[p, 5] *= 2
            aliases[q] = p
            keep.remove(q)
    assert not np.isin(a[list(keep), 1], list(aliases)).any()
    for k in reversed(topo):
        if k not in keep or a[k, 5] != 0:
            continue
        children = [i for i in keep if a[i, 1] == k]
        if len(children) > 1:
            continue
        p = int(a[k, 1])
        assert k not in edges[:, 1] and k not in soma
        if children:
            j = children[0]
            if p < 0:
                a[j, 1:4] = [-1, 0, 0]
            else:
                # Equal series currents. The axial projection lengths add.
                a[j, 1] = p
                a[j, 2] = 1 / (1 / a[j, 2] + 1 / a[k, 2])
                a[j, 3] += a[k, 3]
        keep.remove(k)
    idx = sorted(keep)
    remap = {i: j for j, i in enumerate(idx)}
    b = a[idx].copy()
    b[:, 1] = [remap[int(p)] if p >= 0 else -1 for p in b[:, 1]]
    edges[:, 1] = [remap[int(i)] for i in edges[:, 1]]
    somas = np.array([remap[int(i)] for i in soma], "i")
    order = np.array([remap[i] for i in topo if i in keep], "i")
    real = b[:, 5] > 0
    counts = np.array(
        [real.sum(), (real & (b[:, 14] == 0)).sum(), (real & (b[:, 16] == 0)).sum()],
        "i",
    )
    assert real[: counts[0]].all() and np.all(
        b[order[b[order, 1] >= 0], 0] == b[b[order[b[order, 1] >= 0], 1].astype(int), 0]
    )
    return dict(nodes=b, somas=somas, order=order, counts=counts, edges=edges)


if __name__ == "__main__":
    data = packed()
    print(data["counts"], data["nodes"].shape)
    p = ROOT / "cable" / "packed.npz"
    if p.exists():
        with np.load(p) as z:
            for k, v in data.items():
                np.testing.assert_array_equal(v, z[k])
    else:
        np.savez_compressed(p, **data)
