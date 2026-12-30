# Phase 16 audit log

## Before the corrected replay

* The original controller in design.py never took observations as inputs. Results labeled learned are conditional on the supplied center. They cannot establish a benefit of adapting to outcomes. The new [locked comparison](FEEDBACK_PLAN.md) isolates that contrast with an independent sample.
* Phase 15's interval helper defaulted to seed 151. Phase 16 locked 161. Recompute all affected tables with 161 and compare estimates before replacing intervals. Original files remain in Git. Do not change cohorts, decisions or thresholds.
* Random DAD control draws used the same generator as the simulator, which changed the simulated cohort after batch one. Also its three runs reused the identical action seed. Retain these runs under their original names. Add matched random control using separate generators seeded 11, 29 and 67 and compare on the original common 2,048 scenarios. Inspect eight-step mean and maximum action norm for every method and seed to diagnose instability. Gate stays frozen. The DAD minus static interval was negative. No Step-DAD run is authorized under the gate.
* Prior uncertainty control omitted the locked mean-order verifier. Recompute the missing ordering on stored models, preserving upper and random results. Mask checked indices when computing residual upper bounds regardless of ordering. Report paired actual regret and cost differences with cluster resampling by profile. All comparisons exploratory.
* Previous estimate of 0.00984 mixes four correlated arms over the same 16 HH draws. Keep per-arm estimates. User priorities end at 9B. No extra tenth experimental result is assumed.

## Executed checks

* [Interval audit](interval_audit.csv) compares the prior Git snapshot with 11 replayed tables. No non-interval changes were detected. Run `python3 phase16/interval_audit.py` from a clone with commit 7cc006c.
* [Mouse checks](evidence.py) validate donor, specimen, file and sweep separation against the Phase 15 panel. [Undefined counts](mouse_audit.csv) are predictions, including repeat draws in the random arm. The warnings were extracted with `journalctl --user -u mouse16 -o cat | grep 'STOP: TOTAL NO'`. They arise at the fixed iteration cap. No seed or donor was replaced.
* [Verification checks](audit16.py) cover every profile × ordering × check budget in each completed domain. The source coverage tables were stratified. The new summaries pool by profile, preserving subgroup tables. The [flat simultaneous HH voltage bands](coverage_all-hh.csv) covered 88.28% ID and 43.75% under shift with full width 195.14 mV. In [scaled projected HH verification](verification_all-hh.csv), upper ordering used all eight checks per ID profile at the eight-check budget. Mean certificate 158.62 versus mean regret 3.97. There is no demonstrated savings in that setting.
* [Counts](comparison_counts.csv) are rows by output table, including descriptive summaries and reused contrasts. They are not independent tests. The paired interval helper uses complete pairs. NaN F1 on both-silent traces is never converted to a success. Empty comparisons have no estimable interval.
* Continuous generation and training are separate from the historical reset experiment. [Continuous](continuous.py) checks the original first segment on every native trace before saving. The worker resumes completed profiles and models. A power interruption during one 600-update fit restarts only that fit.

## Recovery and decision tests

The feedback worker completed all 128 per-profile files, then the shell exited with code 127 before summarization. Running the summary directly from those files succeeded. The [separate audit](feedback_audit.csv) checked all 4,608 rows for unique protocols, nested paths except the separately optimized fixed single, fresh centers, equal estimates when paths coincide, and the primary paired interval. No profile was replaced. The primary outcome failed its improvement gate.

The budget field named refresh had stored a terminal state. [Action replay](action_audit.py) recovered counts for every historical action string, preserving the state as fresh_at_end. The [reserve comparison](reserve_diff.csv) used fresh draws only after replaying every original ID arm. A verification or refresh may still be wasted if subsequent scores favor another action. Simulated cost savings exclude simulator runtime.
