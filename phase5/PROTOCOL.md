# Phase V confirmatory protocol

Recorded after screening the first 128 validation schedules and before using the remaining 128 or the calibration and final outcomes. Original schedules and groups were frozen in c8ff4de. The validation screen is exploratory. Report every arm of the locked catalogue, including regressions. The independent confirmation half provides a second descriptive check, without respecification. No calibration or final case may influence a model, cost budget, acquisition policy or architecture. Use the precommitted network seeds 11, 29 and 67 and the minimum discovery-set error at the regular checkpoints. Keep individual seed scores. No cherry-picking schedules, reference amplitudes, event reassignments, or the analysis window.

## Primary comparisons

On 256 new IID cases at the original 1 ms sample grid over [0,80) ms, compare the mean per-case aggregate relative L2. Form signed paired differences, candidate minus comparator. Use paired resampling of independent schedules with 10,000 replicates. Report 95% intervals, and 98.75% for the four primary differences as a Bonferroni family check. Varying schedules pool event and parameter uncertainty. Fixed noise draws within one schedule do not increase the number of independent cases.

1. Does the 20-step temporal scheme with nominally finer delivery, D20, improve upon the unmodified 20-step HNN?
2. Does the three-seed 8192-pair fixed-step cell correction improve D20?
3. Does the three-seed 2048-pair middle adaptive correction improve its mid8 solver?
4. Does the middle adaptive correction improve the original Phase IV recurrent ensemble?

Changes, shifts, other models, fitted policies, secondary endpoints and mechanism comparisons are exploratory. The precision policy is p54, selected under about 60% of full segment steps, with a faster counterpart p57. Also include the strict p34 policy and the fine-grid projected-rate solver. Distinguish calibrated numerical rules from trajectory-supervised neural corrections. A numerical fast path can be substituted in timing or deployment only after equivalent outputs are validated. Include inputs, timing and matched-cost ordinary controls. Describe results against stock HNN and the fastest validated numerical controls separately.

## Generalization and scientific checks

Evaluate all 96 cases per timing shift, gain extrapolation and second proximal pulse. On the first 64 final schedules keep the gains and event seed paired across all seven perturbations. Report finite contrasts with h=0.04 for both gains, upper-layer exclusion of the deep gain, reassignment and 15% receptor changes. On the first 32 repeat h=0.01 and h=0.0025 and four mixed corners for selected models. Spike diagnostics describe internal numerical trajectories only. A dipole-only correction cannot correct their spike times. No extrapolation to other morphologies or in vivo calibration.

On 192 independent calibration cases use the conformal order statistic ceil((n+1)q) of absolute maximum aggregate errors. Compare constant width and ensemble spread plus a fixed 5e-6 nA m floor, nominal levels .5, .8, .9 and .95. Risk scores must be observable without a fine solve. Evaluate simultaneous empirical coverage, width and rejection risk by cohort. Assume exchangeability only for the IID group.

## Inference and measurement selection

Use identical 8 by 8 midpoint gain grids spanning [0.6,1.4] for 64 unseen schedules, conditioning on known external events when supported. Estimate gains with uniform prior and an independent Gaussian likelihood, 14 aggregate samples from 20 to 72 ms every 4 ms, 16 repeated draws, standard deviation 0.001 nA m. Check noise at half and twice this value. Report the prior center and multiple numerical and learned controls. Report separate finite-support calibration using a fresh randomly selected grid truth and matched HNN simulations. For continuous truths also show uniform-within-bin intervals and disclose support error. Compare actual HNN replays at posterior means for the first noise draw, with estimates and truth paired by schedule. No claims of mechanistic improvement from waveform accuracy alone.

Treat measurement selection as exploratory, gated by mean test error <.05, reassignment skill >.90 and aggregate gain finite-contrast errors below .20/.30 (excitatory/inhibitory). These are internal checks for this study. Precompute 14 time points on training schedules only by greedily maximizing expected local log determinant with a Gaussian moment approximation to the box prior. Compare aggregate and optional layer-resolved candidate pools with uniform, random, early, late and doubled uniform measurements. Fine simulator outcomes define all observed data. An improvement under equal budgets requires paired evidence. This design tests observation times under the given drive, with no claim of optimality across other interventions.

## Limits and stopping

Use the bounded queues in the repository. The 38,624 detailed records include multiple step sizes, not 38,624 independent training inputs. Flat fixed-budget size curves and inferior active acquisition justify pausing data growth at 10,240 training pairs. Stop extending architecture families after the current multiscale, time-translation, voltage-supervised and sensitivity controls unless a >3% pilot advantage is replicated. Check numeric stability, replay and archived state. Publish limitations even if an aspirational accuracy threshold is reached.

### Secondary experiment after the transport pilot

Before opening any withheld outcomes, the explicitly specified >3% gate passed on each of the three seeds on val[:128]. Relative error at 2,400 updates fell from .02508, .02516 and .02532 to .02398, .02381 and .02376 with bounded first-order time translation, dense dipole supervision and an auxiliary voltage objective. Register the matched control, the 2,400-update transport arm and its 8,192-pair, 9,600-update extension as secondary comparisons. Use both the gated and ungated pilot rows in interpretation. No change to primary endpoints.
