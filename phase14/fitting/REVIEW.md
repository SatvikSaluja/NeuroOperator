# Adversarial checks in order of consequence

1. Historical specimen or fit-sweep overlap invalidates held-out evaluation.
2. Scoring voltage could enter search.
3. More tuning, proposals, or CPU than declared could explain the advantage.
4. Calibration thresholds may have been chosen after observing a shift.
5. Conditioning on threshold crossing hides failures and reversals.
6. Human cells share historical donors despite specimen separation.
7. A synthetic L5 template is misspecified for Allen recordings.
8. Two square steps may leave entire conductance directions unidentifiable.
9. Raw voltage MSE can be dominated by small timing errors.
10. A finite ABC elite set does not provide calibrated posterior uncertainty.
11. Data generation and GRU training have real amortization cost.
12. Performance can depend on optimizer seed and prior box width.
13. Different processor loads change wall-clock time and legacy benchmark fairness.
14. Rest offsets depend on a measured baseline.
15. Shift tests cannot confer out-of-distribution conformal guarantees.

Audit protocol before verification: direct ID and sweep intersection; inspect held-out access order; verify CPU caps and common initial points; rederive calibration and compare against all shifts; retain threshold counts and per-cell losses. No method selection or changes to outcomes.
