# Adversarial checklist

Ranked by damage if true, Dec 23. An early review allows fixes before the final two days. Treat follow-ups as exploratory. Freeze now, reserve Dec 28–29 for rechecking these five tests and writing. No outreach.

1. The sodium edit failed only because hidden states are directly driven by parameter channels and the input is not clamped after the edit. Compare readout edit with raw sodium step propagated from 16 ms and an untrained-network probe. Same 24 L5 profiles, spike inputs and voltage targets. Report full-trace sodium perturbation from start as a positive-control opportunity. Falsifier for specific hidden causality: no lower delta RMSE than no change.
2. The feedback crossing is a binning artifact. Recount from cached changed events or deterministic replay at 2 and 8 ms widths using the same four bins and gain fit. Bootstrap 12 matched schedules 2000 times. Report missing crossings and conditional intervals. Require all widths in [3,4] and ≥80% finite draws to describe a robust crossing. Count any nonmonotone fallbacks.
3. Discrete posterior widths of zero are numerical artifacts. Add paired ±.001 gain perturbations at the six true parameter pairs with other variables fixed. Compare solver and frozen surrogate local Jacobians. Local Gaussian width 3.92 × sqrt(diag((JᵀJ/4)⁻¹)), full-rank only, split E/I/both. Check centered sensitivity error and direction. This uses the truth to diagnose resolution, never to fit estimates.
4. Short observation windows hide human spikes or sampling misses them. Recount all 229 held-out steps at native rate, same upward 0 mV rule over 56 ms and full one second. Report how many sampled spikes were lost. No fitting or claim about predictions after 56 ms.
5. Size-dependent speedups are scheduling artifacts. Repeat single-thread paired interleaved frozen and 10-step solver inference on all six 128-cell schedules (three seeds, one timing each per pair after warmup). Check original outputs. Require lower RMSE and lower median wall time to retain the restricted comparison. Report paired intervals and total setup break-even.
6. Twelve schedules cannot distinguish a gain crossing from sampling variability.
7. Three seeds share datasets and training history. Seed agreement is not independent biological replication.
8. A 200-step fit tests optimization budget as much as cell-type coverage.
9. A timing-aware loss may lower mean waveform error while worsening firing onset.
10. Dendritic history is an expensive oracle and the somatic control is closer to the target.
11. Calcium removal changes the reference. It cannot identify a unique causal defect in the model.
12. Clipping and gain changes perturb multiple pathways simultaneously.
13. Direct and composed training costs and inductive biases differ.
14. Same-host reruns cannot establish portability across numerical environments.
15. Many unadjusted intervals encourage false discoveries. Report families together.

Use archived seeds 11/29/67, complete paired schedules, raw and centered errors, ±1 ms F1 when scoring timing, and bootstrap seed 803 throughout. For drift, compare sync to the paired no-sync reference. No architecture or checkpoint selection.

## Outcomes of the five checks

1. **Edit specificity failed.** In [all three seeds](edit_control.csv), changing the actual input from the start still increased delta RMSE over zero change by .197–.380 mV. Clamping after 16 ms increased it by .339–.497. A failed edit alone would not identify the cause.
2. **Critical gain is unstable.** The same perturbation counted in 2, 4 and 8 ms windows produced crossings ≤1, 3.44 and 2.67. Only 78.75% of original-width bootstrap samples crossed. The [intervals](bins.csv) condition on a crossing. No general gain law.
3. **Grid collapse confirmed.** [Local sensitivities](sensitivity.csv) yield mean E/I solver widths .0059/.0085 with both populations observed, far below the .075 grid. Local widths are linearized diagnostics, not validated posterior intervals.
4. **Sampling loss did not explain the onset result.** [Native recount](native.csv) found 38 early spikes in aggregate, the same as downsampling, but 536 over full steps. The original test covers the onset alone.
5. **Restricted speed advantage survived.** [Interleaved timing](reclock.csv) on six 128-cell schedules gave 53–55 ms vs 347–353 ms. Each paired RMSE interval was below zero against the 10-step solver. Finer solvers remain more accurate. Six schedules do not establish a scaling law.
