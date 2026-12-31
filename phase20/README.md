# Phase 20 · How accurately must a spike be placed?

**[Follow-up audit and improvements](FOLLOWUP.md)** separate count from timing and evaluate a decoder on 882 chronological forecasts. The earlier results below use unordered fitting sweeps. The shape comparison also changes the insertion rule. Use the follow-up for the matched control.

At 50 kHz, shifting recorded human spike residuals by **1 ms** gave perfect timing F1 at ±1 ms but increased mean squared error by **49.94 mV² [31.50, 69.56]** versus omitting them. This is a diagnostic on historical data. All comparisons are exploratory. [Locks](PLAN.md) · [Native measurements](native_summary.csv) · [Code](native.py)

![Timing cost on two historical panels](timing.png)

## Why rendering lost

[Archive audit](audit.csv) and [replay](oracle.py) confirm that the default multitask renderer worsened 38/38 changed mouse sweeps and 23/23 changed human sweeps. The remaining 65 tied. Other training recipes sometimes improved individual traces. In the 61 changes, eight were false positives, 29 had unequal positive counts and 24 had correct positive counts. Even within those 24, mean MSE increased by 70.08 mV² for mouse and 53.61 for human. If r is the added waveform, the cost is mean(r²) − 2 mean[r(Y−V)]. The second term averaged below zero in both matched-count groups. The added energy failed to align with the residual. [Individual terms](insertion.csv) · [Contrasts](checks.csv) · [Script](checks.py)

| Diagnostic on 92 mouse / 34 human sweeps | Mouse RMSE mV / centered | Human RMSE mV / centered |
|---|---:|---:|
| No insertion | 5.768 / .457 | 8.339 / .665 |
| Existing hybrid | 7.389 / .581 | 10.666 / .865 |
| Recorded events, original renderer | 3.756 / .298 | 5.967 / .464 |
| Predicted events, recorded residual shape | 7.452 / .586 | 10.978 / .892 |
| Recorded events and residual | 2.650 / .215 | 4.833 / .376 |

[All displacements and metrics](oracle.csv). Recorded events give count and timing together. Shape replaces the renderer with local residual insertion, so this is not a pure shape effect. False positives without a recorded shape use the original renderer. Oracle residuals include nonspike error. Sub-bin interpolation can attenuate spikes. At 2 kHz the first mean cost above zero was 1 ms for mouse and 0.5 ms for humans. Native human recordings confirmed the 0.5 ms point estimate (+8.29 [−0.70, 18.45]) with uncertainty spanning zero. Both panels first had a positive lower bound at 1 ms. No exact crossover is identified. Native 0.25 ms rounds to 0.24 ms. Native outputs use the same time span between sampled endpoints. RMSE averages per sweep, centered error is SD(error)/SD(recording). Timing excludes double silence. All intervals resample donors 10,000 times.

## Information available before prediction

[Repeat references](references.csv) · [Code](references.py). Same 613 queries and 93 donors as 19H. Random alternative, leave-one-out mean, median, rest-weighted average and frozen MSE had RMSE 4.100, 3.727, 3.671, 3.664 and 3.559 mV. Rest weighting reduced MSE by 0.332 [0.118, 0.583] mV² over averaging. Additional baseline SD gave a similar 0.325 reduction. These retrospective references use other repetitions, sometimes future recordings. The 72.5% ratio cannot be reduced by subtracting these differences. Nor is it a performance ceiling. [Drift](drift.csv) estimates donor and residual variance of count changes only.

[Chronological probes](history.csv) use only preceding sweeps and prestep information on 887 mouse queries. Current alone scored .211 Brier, adding rest and SD .187, adding sweep rank .219, then previous count and current .118. Drift gave .118. Catalogue type was constant in this panel so its contribution is unidentified. Recorded sweep IDs proxy chronology.

## Distribution forecasts

[Eight event models](prob.csv) · [PR curves](pr.csv) · [Training and scoring](prob.py). Mouse/human Brier scores were .272/.331 for frozen training prevalence, .129/.186 for logistic, .115/.148 for discrete hazard and .127/.146 for multitask. Both multitask versus hazard intervals include zero. Training prevalence differs from observed panel prevalence. First-time likelihood is conditional on spiking. Models without time heads use a pooled training histogram. The two-component mixture conditions a joint Gaussian mixture on features. Neural process counts use a Poisson approximation. Multitask nominal 90% first-time coverage was .933/.870. Prior scaled subthreshold bands covered [35/46 mouse](../phase19/evaluation_uq.csv) and [7/17 human](../phase19/replicate_uq.csv) donors using [the original mask](../phase19/uncertain.py).

[Six trajectory controls](paths.csv) · [Code](paths.py). 32 draws per query with no selection by outcome. Residual mixture had the lowest descriptive energy score (2.993) but only 67.9% marginal coverage. The operator with independent marginal sampling gave 91.4% at 10.12 mV width. Mean traces missed spikes throughout. Count, latency and ISI distribution scores use all samples with 64 ms coding for absent events. These are simple residual controls and frozen heads, including a triangular Gaussian map and AR(1). They do not constitute a trained nonlinear flow or a history-dependent sequence generator. No multiplicity correction or independent claim of superiority.

## External data and limits

[Metadata scan](metadata.csv) · [Code](metadata.py). Across 1,874 series from 84 eligible [Szeged subjects](https://doi.org/10.48324/dandi.001281/0.251110.1752), units say volts, conversion 1e−12, offset zero and description Vm (Volt). Matched clocks ranged from 12.5 to 100 kHz. The release description does not resolve scaling. These data remain excluded from main inference. [121 candidate assets](reserved.json) from [UHN](https://doi.org/10.48324/dandi.000293/0.220708.1652) are reserved by metadata only. Identity aliases, repeat availability and protocol compatibility remain unverified. No confirmation was run.

Run `bash phase20/run.sh` for the [offline checks](verify.py). Use `bash phase20/run.sh replay` with the original Phase 18–19 environments, compiled point model, cached training features, predictions, recordings and DANDI catalogues. Stages can be rerun separately. The new wrapper has been checked offline, not from an empty cache. Outputs include 24 pooled oracle rows plus 24 active subsets, eight native offsets, 16 event model rows, six distribution arms, seven chronological steps and 18 bootstrap contrasts including silent controls. These are dependent summaries.
