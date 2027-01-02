"""Score a complete preselected set of external scores. No file or network access."""

import numpy as np
import pandas as pd


def endpoint(roster, scores):
    """roster lists every intended evaluation sweep after the three history sweeps."""
    keys = ["donor", "cell", "sweep"]
    for table in [roster, scores]:
        if table[keys].isna().any().any() or table.duplicated(keys).any():
            raise ValueError("Missing or duplicate identifiers")
    if roster.donor.nunique() != 50:
        raise ValueError("Requires exactly 50 preselected eligible donors")
    joined = roster[keys].merge(
        scores[keys + ["A10", "point"]], on=keys, how="outer", indicator=True
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Roster and predictions differ")
    values = joined[["A10", "point"]].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid CRPS")
    joined[["A10", "point"]] = values
    cells = joined.groupby(["donor", "cell"])[["A10", "point"]].mean()
    donors = cells.groupby(level=0).mean()
    delta = (donors.A10 - donors.point).to_numpy()
    means = np.random.default_rng(9109002).choice(delta, (100000, 50)).mean(1)
    bounds = np.quantile(means, [0.025, 0.975])
    return (
        delta.mean(),
        bounds,
        bool(bounds[1] < 0 and delta.mean() <= -0.025 * donors.point.mean()),
    )


if __name__ == "__main__":
    # Synthetic fixture. One donor has two cells and unequal numbers of sweeps.
    scores = pd.DataFrame(
        dict(
            donor=list(range(50)) + [0, 0],
            cell=[0] * 50 + [1, 1],
            sweep=[3] * 51 + [4],
            point=1.0,
            A10=[0.96] * 50 + [0.98, 0.98],
        )
    )
    delta, ci, passed = endpoint(scores, scores)
    np.testing.assert_allclose(delta, -0.0398)
    assert passed
    assert not endpoint(scores, scores.assign(A10=0.99))[2]
    for bad in [
        scores.iloc[:-1],
        pd.concat([scores, scores.iloc[:1]]),
        scores.assign(point=np.nan),
    ]:
        try:
            endpoint(scores, bad)
        except ValueError:
            continue
        raise AssertionError("Incomplete or invalid endpoint accepted")
    print(
        "Synthetic only: donor weighting, practical margin and incomplete-data checks passed."
    )
