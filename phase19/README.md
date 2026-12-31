# Phase 19 · What averaging does to biological spikes

**A lower voltage error can reward losing a real spike.** We tested this directly by averaging repeated recordings, shifting identical spike waveforms in time and training different prediction objectives. On an independent human panel, separating event prediction from voltage regression helped detect spikes. Putting them back into voltage traces made the traces less accurate. The [prespecified hybrid test](PLAN.md) failed.

![Repeat averaging, mouse data scaling and frozen human transfer](results.png)

## 1. Can identical inputs produce different spikes?

We matched positive long-square currents within a cell after rounding to 0.1 pA. Other conditions can still vary. In 64 ms windows the [historical replication](repeat_summary.csv) recovered the original 484 pairs from 60 development donors, with timing F1 defined on 70 pairs from 16 donors. Expanding to all available historical cells yielded 2,372 pairs from 238 donors, 599 defined timing pairs from 98 donors and zero exact [duplicate traces](repeat_groups.csv). Occurrence agreed on 89.9% on average, including both-silent sweeps. Timing F1 at ±2 ms was .274 across defined pairs and .489 when both spiked. At 1,024 ms the respective all-defined timing score was .081. The set of defined pairs changes with duration.

At 64 ms, the matched subset had 3.15 mV RMSE within cells versus 9.51 mV between cells of the same catalogue stratum and command amplitude. Timing F1 was .289 when prestep means differed by under 1 mV and .156 for a 1–3 mV difference. These are associations. The between-cell comparison reuses donor responses and is descriptive. The [repeat code](repeat.py) reports the full strata, first latency [quantiles](latency.csv), count variability, prestep effects and [individual pairs](pairs.csv). Overlapping pairs are never treated as independent subjects. Repeatability does not bound the performance of a predictor with different information.

### A controlled test of spike suppression

For each current with at least three repeats, hold out one trial and average the others. In 297 spiking queries from 82 donors, mean squared error fell from 102.41 to 78.59 mV² against a random other trial. Predicted spike occurrence fell from .596 to .127. The paired change was −.469 [−.550, −.387]. The random comparator is averaged over all possible single alternatives. [Results](averaging_summary.csv)

Perhaps silent trials simply diluted the mean. We therefore also restricted the analysis to currents where **every repeat contained a spike**. This uses the held-out label to define a diagnostic subset. The alignment itself uses only first spikes of the other trials. The more stringent original-sampling-rate analysis contained 247 queries from 53 donors. Each donor contributes equally.

| Treatment of other trials | Spike retained | RMSE mV | Centered relative | Timing F1 ±2 ms |
|---|---:|---:|---:|---:|
| One trace, first in frozen order | 100% | 9.95 | .783 | .472 |
| Average unaligned | 29.0% | 8.35 | .657 | .152 |
| Copy one trace, vary only timing, average | 26.7% | 8.85 | .689 | .154 |
| Align to median first spike, average | 100% | 9.68 | .762 | .556 |

Alignment raised RMSE by 1.33 mV [1.03, 1.64] and timing F1 by .404 [.323, .488]. Alignment restores a threshold crossing by construction. Its timing relative to the withheld trial is still uncertain. Timing variation alone was sufficient for substantial spike suppression. This does not prove a learned model computes the exact conditional mean or rule out poor conditioning. The [2 kHz analysis](alignment_summary.csv) and [native-rate analysis](rate_summary.csv) differ because downsampling lost spikes. See [alignment](align.py), [native controls](rate.py) and [group flow](rate_groups.csv).

### Do the trained models behave like a trial average?

This [exploratory follow-up](PLAN.md) used frozen weights. We excluded every training and calibration donor, including the diversity arm. Of 103 remaining mouse donors, 93 had repeats after setting aside the first three sweeps for fitting. These included 42/46 L5 spiny, 17/19 L5 aspiny and 34/38 L2/3 spiny donors. We tested **201 current groups with 613 sweeps**. Each group contributes equally within donor, then donors contribute equally. This repeat subset differs from the last-two-sweep benchmark below. [Eligibility](repeat_flow.csv) · [Group measurements](repeat_model.csv) · [Bootstrap estimates](repeat_model_summary.csv) · [Frozen evaluation](repeat_model.py)

**Averaging explains some spike loss but cannot reproduce all the observed misses.** In 48 groups every trial spiked. Eleven of those groups, from nine donors, still had a crossing after averaging. The MSE ensemble and all three individual seeds produced zero crossings, even with each trial's measured prestep voltage. A finite sample mean includes the scored trials and is noisy. Its crossings cannot establish what the population conditional mean would do.

| Predictor with identical input across repeats | RMSE mV | Centered relative | Timing F1 ±0.5 / 1 / 2 / 5 ms |
|---|---:|---:|---|
| Fitted passive | 4.338 | .344 | 0 / 0 / 0 / 0 |
| MSE voltage | 3.659 | .286 | 0 / 0 / 0 / 0 |
| Nearest fitting trace | 5.371 | .443 | .035 / .078 / .114 / .199 |
| AdEx | 6.585 | .477 | .030 / .046 / .090 / .178 |
| Multitask voltage | 4.161 | .333 | 0 / 0 / 0 / 0 |
| Rendered hybrid | 5.608 | .463 | .040 / .061 / .110 / .186 |

The event head had a Brier score of .1637 against .1644 for the nearest fitting trace's binary prediction. Rendering the events raised RMSE. Using each trial's measured baseline and exact current yielded 3.559 mV (.286 centered) for MSE. Only the shared-input task below permits a common-prediction decomposition.

With shared rounded current and mean fitting baseline, write D for mean trial squared error, W for mean squared deviation from the group mean and B for the prediction's squared distance to that mean. Exactly **D = W + B**. For MSE these were 26.44 = 12.08 + 14.36 mV². These quantities average squared errors before taking any roots, so they differ from squaring the table's mean RMSE. The [independent check](verify.py) computed sample variance again from half the mean squared pair difference on all cached groups.

If trials are independent and exchangeable, S = nW/(n−1) estimates within-group variance and D−S estimates excess prediction error. S averaged 19.17 mV² and D−S was 7.26 [4.75, 10.28] mV². The ratio of means S/D was **72.5% [64.6%, 79.9%]**, 69.9% with at least three repeats and 67.7% with no fitting-current match. Signed estimates were retained. Outcome-selected strata are descriptive only. The empirical reference has no excess-error estimate because it uses the same trials.

**Order matters.** Last minus first repeat in sweep-ID order averaged +0.018 mV [−0.154, +0.197] at rest and −0.100 spikes [−0.183, −0.022]. A systematic count change challenges exchangeability. Hidden state, current rounding and drift can all contribute to S. The ratio describes dispersion in this protocol and cannot establish an irreducible noise floor or a human estimate.

## 2. Where the voltage error went

The earlier 97-donor Phase 18 confirmation cohort is now historical. In a disjoint [regional accounting](regions_summary.csv), 81.49% of squared error in the gated predictions fell near missed spikes. The model generated no threshold crossings, so error from matched-spike timing, width and amplitude cannot be independently estimated for this model. [Component totals](components_summary.csv) are signed changes from sequential cancellation, in order of timing, height and width. Corrections may worsen a match. [Oracle](budget.py) overwrites measured regions for diagnosis only. No query spikes are used to predict voltage.

## 3. The same architecture under different objectives

All mouse panels are **development**. The new [donor split](split.csv) reassigns earlier data without altering Phase 18 conclusions. The main set has 96 training, 30 calibration and 46 evaluation donors. The diversity control replaces 21 training cells with 21 disjoint transfer donors. The evaluation uses the first three fitting sweeps and last two scoring sweeps per cell. Training and evaluation donors never overlap. The model receives the measured query prestep voltage, current amplitude and three fitting responses. This is an assisted prediction task.

The temporal model operates on a fitted RC response and 11 channels including the closest fitting response, silent-fit response and dynamic threshold proxies. The same shared architecture and initialization seeds 191–193 were used for ten objectives. We used 96 training queries per donor, 300 Adam updates, batch 24 and width 24 by default. The [19 recipes and 57 fits](runs.csv) include six training-set sizes, longer training, more width, training-query density and the diversity control. Auxiliary heads are unused when their loss is absent. Equal updates do not imply equal runtime. The [training code](learn.py) and [scoring code](test19.py) define each objective.

| On the same 46 donors | RMSE mV | Centered relative | Occurrence F1 | Timing F1 ±2 ms |
|---|---:|---:|---:|---:|
| RC | 5.861 | .461 | 0 | 0 |
| MSE voltage | 5.321 | .418 | 0 | 0 |
| Huber voltage | 5.358 | .412 | 0 | 0 |
| Multitask voltage alone | 5.768 | .457 | 0 | 0 |
| Multitask with inserted events | 7.389 | .581 | .795 | .130 |
| Adaptive exponential (AdEx) | 8.390 | .610 | .821 | .140 |

The separate multitask event head had occurrence F1 .686 at 12 training donors and .795 at 96. Timing F1 was .169 at 48 and .130 at 96. Scaling did not improve timing monotonically. Silent RMSE fell below 1 mV with several losses, including .885 for Huber. The 96-donor MSE model still had 9.93 mV RMSE on spiking sweeps. [Complete results](evaluation_summary.csv) · [individual seeds](evaluation_seed_summary.csv) · [paired intervals](evaluation_paired.csv).

### What counts as a probabilistic prediction

Voltage MSE targets the conditional mean. Absolute error targets a median. The Gaussian and two-component models use pointwise learned likelihoods. The ensemble is a mixture across seeds. Voltage CRPS is evaluated analytically from expected absolute differences of Gaussian draws. Mixture versus Gaussian mean CRPS was 1.878 versus 2.267 mV. These are marginal predictions and do not specify a realistic joint distribution of full trajectories.

The multitask loss adds a binary likelihood, Poisson count likelihood, and cross-entropies for smoothed event positions and first-event timing. Survival uses discrete hazards and the process control uses an inhomogeneous Poisson intensity. An occurrence score of at least .5 enables decoding, followed by a rounded positive count and separated local modes. The hybrid inserts tapered fit-derived spikes at predicted times, with AdEx or a fixed pulse as fallback. The event head and voltage head can disagree. Rows marked **events** report the original voltage head and the event metrics in separate channels. **Hybrid** scores crossings of the actual rendered voltage. A head score is not evidence for spikes in a waveform.

Gaussian and mixture simultaneous bands both covered 42/46 donors, with mean full widths 151 and 137 mV respectively. The mixture band away from spikes was 13.6 mV wide at 42/46. That mask requires the recorded events and is only diagnostic. Multitask ensemble spread predicted regression RMSE above 8 mV with AUROC .944. Its human AUROC was .789. Thresholds were set using the 28th of 30 donor maxima on calibration only. [Bands and prediction sets](evaluation_uq.csv) · [warnings](evaluation_risk.csv) · [procedure](uncertain.py).

### Continuous longer recordings

At 1,024 ms the frozen MSE network obtained 6.54 mV using short calibration sweeps and 6.10 mV when given longer calibration responses. It did not receive query voltage beyond the prestep baseline. Long recovery tails dilute errors, so full-window scores must not be compared directly with 64 ms onset scores. [Window, future, rate, adaptation and coverage tables](windows_summary.csv) · [continuous evaluation](windows.py).

## 4. External human test

The mouse checkpoints were frozen before scoring. We reserved [23 subjects](replication.json) across [DANDI 000769](https://doi.org/10.48324/dandi.000769/0.231221.2138), [001359](https://doi.org/10.48324/dandi.001359/0.250401.1603) and [001855](https://doi.org/10.48324/dandi.001855/0.260713.1811). Three protocol pilots were excluded by design. Seventeen of the other 20 had at least seven qualifying current steps. The three failures had 0, 5 and 6 usable steps. No replacements. The first eligible asset by the frozen path rule was used without searching for a better cell. Donor independence is based on available subject identifiers, not verified patient identity across institutions. All three releases are from related Patch-seq projects. See [attribution and versions](attribution.json), [alias screen](reserve2.py), [protocol check](native19.py), [quality records](replicate_qc.csv) and [immutable sweep orders](replicate_manifest.json).

| Frozen predictor on 34 sweeps | RMSE mV | Centered relative | Occurrence F1 | Timing F1 ±0.5 / 1 / 2 / 5 ms |
|---|---:|---:|---:|---|
| Fitted passive | 8.840 | .694 | 0 | 0 / 0 / 0 / 0 |
| Multitask voltage | 8.339 | .665 | 0 | 0 / 0 / 0 / 0 |
| Rendered hybrid | 10.666 | .865 | .870 | .041 / .131 / .236 / .249 |
| AdEx | 9.942 | .790 | .757 | .030 / .030 / .134 / .289 |

**Primary criterion failed.** Rendered error exceeded RC by 1.83 mV [0.89, 2.93]. All three individual seeds lost on voltage. The point estimate for timing F1 at ±2 ms exceeded AdEx by .102 [−.100, .302], an inconclusive difference. Always predicting a spike obtained occurrence F1 .807 because 23/34 sweeps spiked. The hybrid advantage over that control was .063 [−.061, .209]. The unrendered voltage head had a secondary RMSE advantage of .50 mV [.22, .80] over RC but produced no spikes. [Primary contrasts](replicate_paired.csv) · [secondary contrasts](replicate_secondary.csv) · [scores](replicate_summary.csv) · [seeds](replicate_seed_summary.csv).

All eligible steps were sampled at 50 kHz. Eight held-out traces changed count on the 2 kHz grid. Against native events, 24/34 spiked. Hybrid occurrence F1 was .851 and timing F1 was .248 at ±2 ms. The input and prediction were unchanged. [Native check](replicate_native_summary.csv) · [external driver](human.py). Transferred bands lost coverage, including 7/17 for the scaled subthreshold band. No distribution-shift guarantee applies. [Coverage](replicate_uq.csv).

All tables use mV, centered relative error SD(error)/SD(voltage), and chronological one-to-one upward 0 mV crossings. Double-silent timing scores are undefined. Occurrence F1 pools sweep labels. Other summary errors give each donor equal weight after averaging applicable sweeps. Intervals are paired 95% percentile intervals from 10,000 donor resamples. For F1, resamples without support are excluded and counted. Uncertainty in a three-seed ensemble is not the same as variability across biological preparations.

## Reproduction and limits

Run `bash phase19/run.sh verify` at the repository root for an offline table and checkpoint audit and figure regeneration. Use `bash phase19/run.sh replay` to replay the research pipeline with saved weights or `bash phase19/run.sh retrain` to train in an empty cache. Cached jobs resume. The full run uses the [Phase 18 environments](../phase18/README.md), compiled point model and Allen cache, plus public DANDI downloads. The function that prescreens aliases needs the original cached Allen catalogue. The committed panels suffice for replay. Respect the project deadline and battery guards. Four one-thread workers are used for training. Set CPU affinity externally if necessary.

The [isolated replay](replay.sh) re-extracted the independent subjects from the downloaded NWB files and recomputed the 442 main scores and six supporting tables with the [saved weights](hashes.txt). [Replay record](REPLAY.txt) · [independent score checks](verify.py). An empty-cache end-to-end retrain has not been verified. The initial mixed-metadata reader, old event-weight wrapper and external export each stopped before affected scoring and were corrected. The screening launcher also required a missing worker argument. No scores were replaced after looking at the results.

Only one primary hybrid gate was applied. All comparisons on prior cohorts, individual seeds, diagnostic controls and uncertainty analyses are exploratory, with no adjustment for multiplicity. The experiment does not establish that spike times are intrinsically unpredictable, that the network models ion-channel dynamics, or that volumetric recordings or new stimulation families would show the same behavior.

## Separate exploratory source with conflicting voltage units

[Tóth and Szöts, DANDI 001281 v0.251110.1752](https://doi.org/10.48324/dandi.001281/0.251110.1752) provide human supragranular recordings from the University of Szeged. The [three protocol pilots](protocol_qc.csv) describe the signal as Vm (Volt), yet the NWB voltage conversion attribute is 10⁻¹². Applying that multiplier gives implausible resting levels. We used the raw-volts interpretation only as a sensitivity analysis. None of these subjects enter the primary result. The source lists CC0 and CC BY 4.0. We report derived measurements and do not redistribute voltage arrays.

Of 95 remaining source subjects, [84 met the sweep requirements](external_manifest.json), giving 168 held-out sweeps and 37 positive sweeps. Under this assumption the fitted RC was better than the mouse-trained voltage head, **3.458 versus 3.713 mV** (.390 vs .415 centered). Rendered hybrid RMSE was 5.705 mV (.602 centered), occurrence F1 .747, timing F1 .011/.021/.028/.048 at ±0.5/1/2/5 ms. This is a negative transfer result subject to unresolved unit provenance. [All assumed-unit results](external_summary.csv) · [paired comparisons](external_paired.csv) · [native spike audit](external_native_summary.csv).

The [ledger](ledger.csv) enumerates 867 reported comparison rows and 656 descriptive entries including 210 repeat follow-up rows. The comparison count includes correlated endpoints, repeated references and seeds. It does not represent 867 independent experiments. [Counting code](ledger.py). The [protocol](PLAN.md) distinguishes precommitted comparisons from follow-up diagnostics after observing a result. The independent cohort uses the DANDI subject field as the unit of analysis. We did not merge the two external sources.
