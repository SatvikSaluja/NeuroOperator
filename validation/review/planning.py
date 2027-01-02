"""Sensitivity analysis for recruitment and BOTH conditions of proposed success."""

import numpy as np
import pandas as pd
from scipy.stats import binom, t, norm, chi2
from scipy.integrate import quad
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
reference = (
    pd.read_csv(root / "history.csv")
    .query("panel=='bio' and control=='point'")
    .ref.item()
)
# Historical paired SD from the 19-key CRPS comparison (design.csv).
sd = 0.002872427051459176
n = 50
margin = 0.025
rows = []
for loss in (0.1, 0.2, 0.25, 0.30):
    eligible = binom.sf(n - 1, 63, 1 - loss)
    for inflation in (1, 2):
        se = sd * inflation / np.sqrt(n)
        critical = t.ppf(0.975, n - 1)
        for gain in [0, 0.015, 0.025, 0.03, 0.05]:
            # Normal paired differences with fixed baseline. Condition on sample variance.
            def integrand(u):
                limit = max(margin * reference, critical * se * np.sqrt(u / (n - 1)))
                return chi2.pdf(u, n - 1) * norm.cdf((gain * reference - limit) / se)

            joint = quad(integrand, 0, 5 * n, epsabs=1e-11)[0]
            rows.append(
                dict(
                    exclusion=loss,
                    sd_multiplier=inflation,
                    true_gain=gain,
                    reach_50=eligible,
                    pass_given_50=joint,
                    reach_and_pass=eligible * joint,
                )
            )
table = pd.DataFrame(rows)
table.to_csv(root / "planning.csv", index=False, float_format="%.10g")
print(table.query("exclusion==0.2 and sd_multiplier==2").to_string(index=False, float_format="%.10g"))

screen = pd.read_csv(root / "external_screen.csv")
required = {(s, m) for s in ["mouse", "human"] for m in ["energy", "brier"]}
if len(screen) != 4 or set(zip(screen.scope, screen.metric)) != required:
    raise ValueError("Incomplete historical screen")
failed = screen.loc[~(screen.hi < 0), ["scope", "metric", "hi"]]
print("Historical contrasts failing the eligibility screen:")
print(failed.to_string(index=False, float_format="%.10g"))
