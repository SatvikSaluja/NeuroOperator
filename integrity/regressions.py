"""Negative controls for scoring, masks, and future information."""

import sys

sys.path[:0] = ["phase9", "phase6", "phase7"]
from evaluate import metrics, frozen_predictions, responses, np
from windows9 import require
from common import match

with np.errstate(all="raise"):
    z = np.zeros((2, 128))
    m = metrics(z - 65, z)
    assert (
        m["constant"] == 2 and np.isnan(m["relative"]) and np.isnan(m["raw_relative"])
    )
    assert m["mV"] == 65
    m = metrics(z - 65, z - 65)
    assert np.isnan(m["F1"]) and m["mV"] == 0
    a = z - 65
    b = a.copy()
    a[:, 15:18] = 10
    b[:, 16:19] = 10
    assert metrics(a, b)["F1"] == 1
    assert metrics(a, b, 16)["F1"] == 0
    assert len(match(np.array([1, 2]), np.array([3]), 2)[0]) == 1
    assert len(match(np.array([1]), np.array([4]), 2)[0]) == 0
    x = np.zeros_like(a)
    x[:, 16:] = 0.5
    expected = dict(frozen_predictions(x))
    assert set(expected) == {11, 29, 67}
    for name, seed, v in responses(x, np.full_like(x, np.nan)):
        if name == "frozen":
            np.testing.assert_array_equal(v, expected[seed])
        if name == "offset":
            assert np.isnan(v).all()
try:
    require(False, "ambiguous step")
except ValueError:
    pass
else:
    raise AssertionError("invalid input accepted")
print(
    "Scoring, one-to-one spike tolerance, baseline masking and input rejection passed."
)
