# When is choosing the experiment worth it?

[Scope and remaining gaps by priority](STATUS.md) · [Audit and corrections](CORRECTIONS.md)

This is an exploratory extension. The central distinction is between the value of knowing a local sensitivity matrix, the value of an acquisition policy, and the value of a better inverse solver. See the [prospective decisions](PLAN.md) and [bounds](theory.md).

![Paired recovery and held-out mouse sweep comparisons](decisions.png)

[Figure script](decision_figure.py) · [Profile means](feedback_means.csv) · [Feedback contrasts](feedback_vs_frozen.csv) · [Donor contrasts](mouse_diff.csv)

## What the comparisons establish

The [numerical score experiment](ceiling.py) compared the best per-profile protocol at a supplied center against the best mean protocol on 64 independent development profiles. The first 128 in-range test draws per system gave the following differences for the 128-protocol library. Intervals resample test profiles with the fixed choice held fixed. They omit development-selection variability.

| System | Single-protocol information advantage | Best pair advantage |
|---|---:|---:|
| [Heat](ceiling-heat.csv) | 0 | 0 |
| [Lotka–Volterra](ceiling-lv.csv) | 0.029 [0.020, 0.040] | 0.037 |
| [Hodgkin–Huxley](ceiling-hh.csv) | 6.033 [5.530, 6.544] | 5.485 |

The ceiling uses the numerical projected log determinant and compares local centers. It is neither recovered parameter error nor evidence that an adaptive algorithm can achieve it. All systems share 32, 64 and 128 nested candidate sets and exact random single and pair expectations. The [design replay](design.py) adds greedy sequences through eight measurements. Fixed single and pair designs are separate choices. The learned controller uses partitions of the supplied center and greedy predicted information updates. Its sequence depends on the center and previous designs, without reacting to newly observed voltages. Numerical baselines see candidate slopes. The approximator fits full-depth randomized partitions to identity codes on development profiles and linearly combines the corresponding stored Jacobians. All arms use the same ridge or constrained linear update. The held-out linearized trace is labeled separately from [direct simulator replay](holdout-hh.csv).

On the first 16 HH profiles with 32 candidates, learned selection plus trust-region fitting gave [0.00631 parameter MAE and 0.0994 mV held-out chirp RMSE](hh-solver.csv), centered relative error 0.00393 and spike F1 1.0 at ±1 and ±0.5 ms. The [same selection](nonlinear.csv) with local ridge gave 0.02254 MAE. The supplied center alone averaged 0.01309. The [paired comparison to fixed selection](hh-selection.csv) with trust-region fitting was −0.00198 [−0.00416, +0.00037]. The study cannot establish an acquisition advantage. The [solver script](nonlinear.py) checks equivalence of its accelerated HH implementation against archived truth and preserves unconverged fits. The 12-evaluation limit is a solver argument. Finite-difference probes can cost additional calls. These are short synthetic traces with nearby starting values.

### Does reacting to observations improve estimates?

In the [prospectively locked feedback comparison](FEEDBACK_PLAN.md), both policies refit the same nonlinear model after every observation. Only the parameter vector used to choose the next protocol changed. The [experiment](feedback.py) included 128 fresh Hodgkin–Huxley profiles, 32 candidate protocols and one common initial pulse. After four extra measurements, [feedback changed 41 sequences](feedback_audit.csv). It did not pass the improvement gate. The paired difference in normalized parameter MAE was +0.000099 [−0.001155, +0.001344]. [All four measurement counts](feedback_vs_frozen.csv) had intervals spanning zero. [Fixed-design contrasts](feedback_vs_fixed.csv) likewise fail to establish an advantage at four measurements.

| [Four extra measurements](feedback_means.csv) | Parameter MAE | Independent chirp RMSE mV | Centered relative error | Spike F1 ±1 / ±0.5 ms |
|---|---:|---:|---:|---:|
| Feedback | 0.00945 | 0.183 | 0.00727 | 1 / 1 |
| Frozen center for selection | 0.00935 | 0.197 | 0.00786 | 1 / 1 |
| Fixed protocols | 0.00885 | 0.167 | 0.00668 | 1 / 1 |

All [individual paths](feedback.csv) include cumulative unsuccessful fit stages. The independent chirp is short and noiseless. The high spike scores are specific to that protocol. Feedback used a kernel estimate of local information, not a trained recurrent design network. All methods use numerical inversion. [Audit](audit16.py).

### Can the optimizer use its remaining budget?

The [joint budget prototype](budget.py) uses simulated relative costs and expected posterior trace reduction, ensemble spread and pending parameter motion. It refreshes local information at a fixed center. It has no validated wall-time model. [HH error increased](budgetdiff-hh.csv) by 0.01532 [0.00217, 0.03044] relative to the fixed action schedule. The [calibration analysis](reliable.py) stores absolute, scaled and local coverage and verification diagnostics, including conditional strata. Zero certificate means no further numerical check under that bound, conditional on coverage. Neither uncertainty efficiency nor a performance guarantee under shift is established.

After an [action-log audit](action_audit.py) found spending after the final update, we [locked a reserve rule](RESERVE_PLAN.md) on a separate set of 128 HH profiles. [The replay](reserve.py) first reproduced all 384 original in-range policy paths and their error metrics. [Reserving budget](reserve_means.csv) lowered mean simulated cost from 3.984 to 3.502 units. The [MAE change](reserve_diff.csv) was −0.00058 [−0.00181, +0.00015], with 106 ties, 14 improvements and 8 losses. The fixed schedule still had lower MAE by 0.01170 [0.00334, 0.02131]. These are local linear updates on a separate cohort. Costs exclude the real cost of initial and acquired numerical derivatives. No wall-clock advantage follows.

The [matched sensitivity analysis](factor.py) reused archived fitting errors and observations at the same profiles. In [20 dimensions](factor.csv) the hybrid placed 99.28% of squared error in the weak half, versus 40.58% for clipped local ridge on those same observations. This removes the profile change from that particular contrast. Nonlinear historical optimizers are only compared under their original noiseless settings. The original shuffled subsets used tangent simulations at 30-D reference profiles. The following [locked follow-up](FACTORIAL_PLAN.md) used actual HNN trajectories.

### Nonlinear fits can improve while the remaining error concentrates

The [subset experiment](masked.py) compared the initial clipped ridge estimate with the best of four proposals using Broyden updates. Only the two fitting currents determined the choice. Three held-out currents scored the fit. The same 32 profiles contributed to each condition. Noise and parameter masks were paired. The weak eigenspace here is computed at the default, whereas the original 99.28% used sensitivities at truth and a different optimizer. These are different estimands.

| [Original parameter order, noiseless](masked_diff.csv) | Held-out RMSE mV, initial → refined | Centered relative error | Weak-half share | Gain MAE |
|---|---:|---:|---:|---:|
| 10 gains | 5.54 → 3.87 | 0.163 → 0.112 | 58.6% → 69.3% | 0.115 → 0.105 |
| 20 gains | 6.60 → 4.72 | 0.198 → 0.138 | 40.0% → 48.2% | 0.129 → 0.125 |
| 30 gains | 9.40 → 6.11 | 0.292 → 0.176 | 29.4% → 47.8% | 0.138 → 0.129 |

Across [26 related comparisons per endpoint](masked_counts.csv), every mean voltage RMSE and gain MAE decreased while every weak-half share increased. A larger fraction can coexist with lower total error. Paired intervals excluded zero for 24 RMSE changes and 12 MAE changes. At 30 gains in the noiseless arm the RMSE change was −3.29 mV [−4.81, −1.93], with spike F1 rising from 0.885 to 0.947 at ±1 ms and 0.772 to 0.931 at ±0.5 ms. [All trials](masked.csv) · [Contrast counts](factor_summary.py). The extra solver calls and repeated profiles preclude claims of equal-cost superiority or 26 independent replications.

At 1,024 ms the [clock ablation](horizon.py) lowered the three-seed RMSE from 333.20 to 17.64 mV by wrapping time, yet centered relative error remained 1.010 and both spike F1 scores were zero. The same four profiles were reused from Phase 15. See [wrapped seed 11](horizon-wrap-11.csv), [29](horizon-wrap-29.csv), [67](horizon-wrap-67.csv) and [native 11](horizon-native-11.csv), [29](horizon-native-29.csv), [67](horizon-native-67.csv). Concatenated training labels encode a reset and grid interpolation adds no new solver information.

Using [continuous native-grid training](continuous.py) instead of concatenation, the [mixed-horizon arm](continuous.csv) reduced 256 ms RMSE from 30.91 to 16.03 mV relative to its matched 64 ms control. Centered relative error went from 1.490 to 0.867, yet mixed-horizon spike F1 was zero at both tolerances. At 1,024 ms all three arms had zero F1 and relative error above one. Each arm uses three seeds and 128 training profiles. These controls reuse the same four evaluation profiles, so the results are exploratory. They cannot be pooled with the larger original training set.

### Why a periodic input can hide state

For a repeating drive, a repeating clock and circular Fourier layers force identical output blocks. The [periodic prediction lower bound](theory.md) was 15.29 mV at 256 ms. This is a target-only diagnostic for the repeated-input architecture. We [locked two controls](BAND_PLAN.md) after observing failure. [Frequency rescaling](band_layers.py) keeps the highest represented physical frequency constant. The [clock change](continuous.py) tags later blocks with a bounded offset. Results use the same three seeds and four reused profiles.

| [At 256 ms](band.csv) | RMSE mV | Centered relative error | F1 ±1 / ±0.5 ms | Relative Jacobian error |
|---|---:|---:|---:|---:|
| Wrapped clock | 16.03 | 0.867 | 0 / 0 | 0.999 |
| Rescaled frequencies only | 17.67 | 0.939 | 0.054 / 0.006 | 1.000 |
| Elapsed block cue only | 10.68 | 0.588 | 0.330 / 0.296 | 0.996 |
| Both changes | 10.59 | 0.591 | 0.605 / 0.577 | 0.993 |

At 1,024 ms, both changes reduced RMSE from 17.72 to 14.60 mV, with centered relative error 0.864 and F1 0.248 / 0.239. The Jacobian error was 1.000. The waveform improved but the response to parameter perturbations remained unreliable. [All paired differences](band_diff.csv) average seeds within profile and bootstrap the four profiles. [Analysis script](band.py). These narrow intervals cannot quantify generalization across cell types.

## Outside data and negative controls

In [the Allen mouse replay](mouse.py), 63 of [64 distinct reserved donors](sources.json) had sufficient long-square sweeps. Training used the prior mouse panel. The [independent check](evidence.py) verified donor separation and disjoint acquisition and scoring sweeps. The [response-weighted policy](mouse_diff.csv) increased neural predictor RMSE by 0.383 mV versus fixed selection (paired donor 95% interval 0.125 to 0.654). Covariance-only selection differed by +0.086 mV (−0.214 to 0.394). All five training fits reached the [iteration cap](mouse_warnings.txt). These are exploratory comparisons of short windows.

| [Acquisition and predictor](mouse_audit.csv) | RMSE mV | Centered relative error | F1 ±1 / ±0.5 ms | Both silent |
|---|---:|---:|---:|---:|
| Fixed, neural | 6.531 | 0.507 | 0.020 / 0.020 | 82/126 |
| Response-weighted, neural | 6.915 | 0.561 | 0 / 0 | 85/126 |
| Fixed, passive RC | 4.858 | 0.358 | 0 / 0 | 86/126 |

Spike F1 excludes both-silent windows. The passive baseline has lower voltage error here and fails to recover spikes. Response-weighted neural RMSE was 3.71 mV on silent windows and 13.34 mV on spiking windows. [Per-sweep outcomes](mouse.csv) include all baseline and random arms. This panel tests a separate response regressor, not the cortical operator.

[Cross-fitted diagnostics](rank.py) used profile-disjoint folds. Adding Jacobian error to waveform error reduced [mean squared regret prediction error](incremental.csv) on Hodgkin–Huxley from 7.80 to 6.79. The profile bootstrap interval for joint minus waveform was −1.42 to −0.62. Heat also improved, while the Lotka–Volterra interval spanned zero. The [intervals](evidence.py) condition on fitted folds and do not include refit uncertainty. Jacobian error requires reference derivatives, so this is explanatory.

The reduced [DAD policy](dad.py) failed its [gate](gate.csv). On [shared source-location draws](reference_check.py), DAD scored 3.812 nats, the optimized static policy 4.482, random 3.912 and the published JADAI checkpoint 4.784 at eight measurements. See [paired contrasts](reference_pairs.csv) and [all training seeds](matched_reference.csv). Seed 67 scored 2.198 for DAD. Its largest action norm was 23.68. We retained it and skipped Step-DAD. The checkpoint comparison lacks training-cost parity and concerns a different system.

The [correction log](CORRECTIONS.md) explains earlier limitations. An [archive comparison](interval_audit.py) found [no changed point estimates](interval_audit.csv) across 6,394 rows, with 5,178 changed bootstrap intervals. Verification now includes mean-order and random-order baselines. At four checks in the in-range HH flat projected setting, [upper-bound ordering tied mean ordering](ordering-hh.csv) and reduced mean regret by 3.45 against random order. [Paired verification audit](audit16.py).

## A tighter bound did not save simulator calls

The [projected bound](theory.md) uses a nonlinear upper bound on changes in log determinant. In the [separate fixed-order replay](certificate.py), all policies scored the **mean Jacobian**. The original verifier averaged scores from separate Jacobians, so comparisons stay within each experiment.

Across the 128 [in-range HH profiles](cert_means-hh.csv), the mean upper bound on regret after eight checks fell from 2,571.38 for the global linear bound to 860.74 for the projected linear bound and 10.76 for the projected asinh bound. Mean realized regret remained 2.08. All three performed all eight checks. Direct utility calibration gave an even smaller mean bound of 8.01, but its simultaneous coverage fell from 92.2% in range to 60.9% on 64 shifted profiles. The corresponding projected asinh coverages were 100% and 90.6%. These empirical fractions confer no guarantee under shift. [Paired contrasts](cert_diff-hh.csv) · [Heat](cert_means-heat.csv) · [Lotka–Volterra](cert_means-lv.csv)

## Reproduction and pending work

This is a continuation on the provisioned cluster. From the repository root use `bash phase16/status.sh remote` to inspect and `bash phase16/resume.sh distributed` to resume after a WSL restart. Check AC power first. The helper assumes the existing SSH configuration, 16 local logical CPUs, Phase 15 cache, Phase 14 simulator environments and compiled mechanisms. It resumes the queued campaign, not a fresh-clone reproduction. Dell workers own disjoint slots 4–19 modulo 20. The local machine owns 0–3. Each reference profile saves 22 partial solves of 130 traces. The local cache stores checkpoints, raw candidate arrays and intermediate decisions. Tracked CSV files are study outputs. Stop dates and power checks are in [library.py](library.py). A stopped service can indicate completion or a failure, so check its expected files and journal. User services do not survive a reboot automatically.

The [DAD reference](dad.py) follows the [author benchmark](https://github.com/ae-foster/dad/tree/4b1008174e1531d1f14601d83cef481c0f586f36) with smaller budgets. The [JADAI evaluator](external.py) reads the [published source-finding checkpoint](https://github.com/bayesflow-org/JADAI/tree/399da65a7c2dfaf30d6e9be42ac542eff9000a7e) using passive state placeholders. It evaluates the policy only. The [stepwise experiment](step.py) is a restricted implementation inspired by [Step-DAD](https://proceedings.mlr.press/v267/hedman25a.html), gated on the DAD comparison. These are separate reference tests. No transfer or published baseline victory is claimed. Additional checks include [six-model decision diagnostics](rank.py), [independent donor selection](select.py) and [mouse replay](mouse.py). The original covariance acquisition depends only on selected indices. Its posterior mean uses acquired responses. The separate response-weighted acquisition updates the weights using observed deflections. All methods receive the held-out trace’s prestimulus resting voltage. Neither method demonstrates human transfer.
