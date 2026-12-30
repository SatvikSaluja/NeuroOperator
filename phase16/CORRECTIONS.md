# Phase 16 audit log

## Before the corrected replay

* The original controller in design.py never took observations as inputs. Results labeled learned are conditional on the supplied center. They cannot establish a benefit of adapting to outcomes. The new [locked comparison](FEEDBACK_PLAN.md) isolates that contrast with an independent sample.
* Phase 15's interval helper defaulted to seed 151. Phase 16 locked 161. Recompute all affected tables with 161 and compare estimates before replacing intervals. Original files remain in Git. Do not change cohorts, decisions or thresholds.
* Random DAD control draws used the same generator as the simulator, which changed the simulated cohort after batch one. Also its three runs reused the identical action seed. Retain these runs under their original names. Add matched random control using separate generators seeded 11, 29 and 67 and compare on the original common 2,048 scenarios. Inspect eight-step mean and maximum action norm for every method and seed to diagnose instability. Gate stays frozen. The DAD minus static interval was negative. No Step-DAD run is authorized under the gate.
* Prior uncertainty control omitted the locked mean-order verifier. Recompute the missing ordering on stored models, preserving upper and random results. Mask checked indices when computing residual upper bounds regardless of ordering. Report paired actual regret and cost differences with cluster resampling by profile. All comparisons exploratory.
* Previous estimate of 0.00984 mixes four correlated arms over the same 16 HH draws. Keep per-arm estimates. User priorities end at 9B. No extra tenth experimental result is assumed.
