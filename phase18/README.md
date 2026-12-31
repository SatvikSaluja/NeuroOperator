# Phase 18 · Voltage improved, spikes did not

On **97 independent Allen mouse donors**, a three-seed gated temporal residual reduced 64 ms voltage RMSE from **5.256 to 4.794 mV**. It improved 79 donors but predicted no spikes. The [prespecified combined criterion](PLAN.md) failed.

![Independent mouse confirmation](confirmation.png)

## What the comparison tests

Each cell provided three current-step responses for fitting. We predicted two different sweeps from the same cell. The inputs included each query's mean prestep voltage and amplitude. This measures prediction on new sweeps after cell-specific calibration. It cannot establish prediction from a current command alone. The window includes 16 samples before the step. The recordings are sampled every 0.5 ms. All candidate responses were evaluated against the same held-out voltages.

The base model estimates a positive resistance for each of six time constants and chooses the least-squares fit. The gated model adds a temporal convolutional correction multiplied by a learned sigmoid gate. Inputs include the fitted response, a fit using silent sweeps when available, current, time, prestep voltage, fitted parameters, spike threshold proxies and the nearest-amplitude **fitting** trace. The [training code](neural.py) used 12 historical donors, 96 random queries per donor, seeds 181–183 and 300 updates per seed. The [development cohort](neural_phase16_summary.csv) of 63 different donors also served as exploratory calibration. We froze the [candidate](PLAN.md) and [new donor order](fresh_sources.json) before scoring. No model selection used the independent comparison.

## One independent primary comparison

| Model | RMSE, mV | Centered relative error | Occurrence F1 | Timing F1 at ±0.5 / 1 / 2 / 5 ms |
|---|---:|---:|---:|---|
| Fitted RC | 5.256 | .440 | 0 | 0 / 0 / 0 / 0 |
| Gated residual | 4.794 | .383 | 0 | 0 / 0 / 0 / 0 |
| Direct temporal output | 4.798 | .387 | 0 | 0 / 0 / 0 / 0 |
| Adaptive exponential (AdEx) | 7.147 | .542 | .767 | .046 / .057 / .119 / .268 |
| Gated plus AdEx spike overlay | 5.429 | .428 | .767 | .046 / .057 / .119 / .268 |
| Gated plus nearest spike overlay | 5.904 | .492 | .795 | .026 / .033 / .076 / .253 |

Only gated versus fitted RC was primary. The mean paired reduction was 0.462 mV (8.8%, 95% donor bootstrap interval 0.299–0.628). Single-seed errors were 4.871, 4.857 and 4.768 mV. The direct voltage head has almost identical accuracy and uses the same engineered inputs. These results do not establish that a gate or residual connection is necessary. See [main results](neural_fresh_summary.csv), [paired wins](paired_fresh.csv), [spike controls](overlay_fresh_summary.csv), [overlay code](overlay.py) and [verification](verify.py).

RMSE is calculated per sweep, then averaged within donor, then across donors. Centered relative error is SD(error) / SD(reference). Intervals resample donors 10,000 times. Occurrence F1 pools sweep labels. Spike timing uses one-to-one upward 0 mV crossings, excludes double-silent pairs and averages defined scores within donors. The ensemble had 113 double-silent sweeps and missed all 81 other sweeps. Both it and RC had count MAE 0.588. [Scoring definitions](scoring.py) and [all held-out rows](neural_fresh_scores.csv).

* **Silent and spiking sweeps.** On silent sweeps RC and gated RMSE were 1.535 and 1.067 mV. On spiking sweeps they were 10.493 and 9.988 mV. The paired reduction on the latter was 0.505 mV (95% interval 0.238–0.776). Masking −2 to +5 ms around recorded spikes identified 6.58% of samples with 81.49% of gated squared error. This is a descriptive partition, not a causal attribution. [Partition](strata_fresh.csv) · [code](diagnostics.py).
* **Features.** AdEx achieved count MAE 0.258, but latency was defined in only 51 of 194 cases. Independent eFEL measurements gave a 7.91 ms first-spike MAE for those 51 cases. Gated AP amplitude, width and latency were undefined for every sweep. The [feature errors](check_feature_errors.csv) include missing counts. [Extractor](features.py). Minimum current among just two scoring sweeps is a sampling proxy for rheobase. Positive steps do not measure classical hyperpolarizing sag.
* **Repeatability.** Of 484 repeated-current pairs at 64 ms in development, just 70 from 16 donors had defined timing F1. Their mean at ±2 ms was .134 (interval .031–.281). This provides context, not an upper bound. [Results](repeat_intervals.csv) · [code](precision.py).
* **Uncertainty.** Nominal 90% simultaneous bands covered both sweeps for 81/97 donors at a mean width of 163 mV. Fit-residual scaling covered 89/97 at 637 mV. For RMSE above 8 mV, passive excursion and ensemble disagreement scored .859 and .837 AUROC. The difference interval crossed zero. These bands are too wide for spike localization. [Coverage](coverage.csv) · [risk](detection.csv) · [paired uncertainty](risk_intervals.csv) · [code](reliability.py).
* **Human stress test.** All 42 human donors in the Allen catalogue were previously exposed or reserved by the alias screen. Nine previously studied donors remained eligible for this historical comparison. Gated RMSE 3.242 versus 3.456 mV for RC, paired difference interval −.528 to +.001 mV. Timing F1 remained zero. This is inconclusive for human generalization. [Identity screen](human_audit.json) · [scores](neural_historical_summary.csv) · [selection](shifts.py).

## Transfer and sampling audit

The [cohort register](cohorts.csv) links each specimen to the original Allen file, digest, eligibility, role, fitting and scoring IDs. Across the five groups, [6,269 long squares](enrollment.csv) were screened. We enrolled all 100 remaining eligible catalogue candidates for the first mouse panel. After donor-alias exclusions no further layer 5 spiny donors remained in this catalogue. Transfer used two separate panels of 40 additional candidates each. These were chosen after the primary result and are exploratory. All arms used the frozen mouse weights and the original fit procedure.

| Mouse stratum | Donors | RC → gated RMSE (mV) | Centered error | Paired change, 95% interval (mV) | Donors improved |
|---|---:|---:|---:|---:|---:|
| Layer 2/3 spiny | 38 | 5.408 → 4.650 | .381 → .319 | −.758 [−1.096, −.470] | 29 |
| Layer 5 aspiny | 40 | 5.968 → 4.780 | .422 → .357 | −1.188 [−1.672, −.755] | 36 |

[Scores](shift_by_type.csv) · [paired differences](paired_shift.csv) · [coverage](coverage_by_type.csv) · [code](aggregate.py). Both strata had zero gated occurrence and timing F1. Ten transfer candidates had layer conflicts. The strata describe catalogue labels.

**Native spikes matter.** The primary protocol uses 2 kHz scores. A [prespecified follow-up](native.py) checked [original-rate crossings](native_events.csv) between the same sampled endpoints because 266 of 1,401 eligible transfer sweeps had inconsistent full-step counts. The exact 64 ms window had different counts on 18/80 layer 5 aspiny sweeps, with nine changing occurrence status, compared with 1/76 layer 2/3 spiny sweeps and 1/194 primary sweeps. The gated model missed all **82** native-positive primary sweeps. AdEx occurrence F1 changed from .767 to .761 and timing F1 at ±2 ms from .119 to .096. The native test changes the reference events only. Waveform errors remain at 2 kHz. See [complete event table](native_summary.csv). The counts should not be interpreted as perfectly observed biological events.

## Development findings and failures

The [audit](preprocessing_validation.py) verified 76 historical NWB hashes and [1,743 long squares](sweep_quality.csv). Fifteen specimens had conflicting layer annotations. The independent [100-file screen](fresh_qc.csv) retained 97 donors with seven or more usable positive sweeps. Six had layer conflicts. They stayed in the analysis. [Stratification](strata_fresh.csv) shows a similar mean reduction for donors without conflicts. The [AllenSDK reader](https://github.com/AllenInstitute/AllenSDK/blob/master/allensdk/core/nwb_data_set.py) explains the older IVSCC version 1.0 conversion convention. Native and resampled spike counts, drift and metadata flags remain visible. Temperature is often unknown.

The original 4.808 mV result was reproduced on the 63 development donors. It is a different cohort from the 5.256 mV confirmation baseline. Double-exponential fitting reached 4.759 mV. Silent-only fitting gave 4.551 mV overall, with an interval crossing zero. Extrapolating the 64 ms RC fit through 1,024 ms gave 10.317 mV on the future segment. [Passive models](passive.py) · [all windows](passive_summary.csv) · [late responses](late.csv).

The separate joint event head improved occurrence detection to .765 with ±2 ms timing F1 .107. The associated voltage prediction still missed all spikes. [Code](events.py) · [results](events_summary.csv). The [point](active_summary.csv) and [conductance](hh_summary.csv) models did not beat fitted RC on voltage. Neither the [bounded optimizer controls](opt_summary.csv) nor the [HH residual](conduct_summary.csv) demonstrate that physiological parameters were recovered. The HH control uses classical 6.3 °C kinetics and an effective density conversion. It is a deliberately mismatched reference. Stylized AdEx pulses do not establish AP shape fidelity.

With two extra measurements, gated RMSE was 4.120 mV for the fixed sequence, 4.118 for random and 4.250 for disagreement. The latter minus fixed interval was −.059 to +.319 mV. Passive Fisher, weakest-axis and energy criteria often select the same current because the linear-response Jacobian scales with amplitude. Eligibility changes at larger budgets. [All policies and denominators](acquisition_summary.csv) · [implementation](acquire.py).

## What longer observations changed

In three prespecified development donors, the [staged HNN fit](hnn.py) barely altered [64 ms RMSE](hnn_scores.csv), from 17.412 to 17.299 mV, against 7.269 mV for RC on the same sweeps. These are three parameterizations of one template. Each Jacobian uses the strongest of the three fitting currents. Average effective rank rose from 16.7 at 64 ms to 20 at 5,008 ms, while the 15% linear response remained below our noise proxy for all 90 donor-coordinate pairs. Basal calcium-activated potassium conductance remained numerically inactive. Its largest [.85,1.15] endpoint waveform difference was below 1e−9 mV RMS across the tested horizons. A longer protocol alone did not replicate the previous synthetic activity result.

[Horizon comparison](long_local.csv) · [solver steps and perturbations](hnn_local.csv) · [finite interventions](hnn_range.csv) · [Fisher and correlations](hnn_matrix.csv) · [directions](hnn_directions.csv) · [profiles](hnn_profiles.csv) · [methods](profile18.py). The profiles approximate the forward map by its tangent and reoptimize bounded nuisance coordinates. The diagonal noise assumption ignores temporal correlations and gross model mismatch. A nonzero slope, higher rank, or narrow local approximation cannot establish biological identifiability.

The [range summary](range_summary.csv) makes the perturbation size explicit. At 64 ms, moving from the minimum to maximum gain produced RMS change at or above the noise proxy in 3/90 coordinates, soma capacitance in each donor. The smaller 15% local perturbation was below it in every case. With the fixed gain bounds, [CMA-ES reduced near-boundary coordinates](optimization.csv) on the separate three-parameter point model from 83.6% to 64.6%, but RMSE barely changed (18.357 to 18.320 mV). [Optimization protocol](optimize.py). These saturation rates cannot be compared directly to a different 30-parameter fit.

## Scope and verification

The [comparison ledger](comparisons.csv) counts 813 reported paired RMSE contrasts, including 362 all-sweep rows, individual seeds, stratum splits and repeated comparators. They are dependent. Exactly one primary comparison was planned. Confidence intervals for the remaining contrasts are descriptive with no multiplicity correction. Counts exclude single-arm descriptive metrics and the native spike rescoring. [Replay evidence](REPLAY.txt) records an isolated [checkpoint replay](check_replay.sh) matching 6,984 rows from the saved weights and existing extracted sweeps.

The evidence supports lower short-window voltage error on these mouse protocols. It does not establish accurate spiking, recovery of real conductances, an adaptive acquisition advantage or transfer to independent humans. The 12 training donors and 63 development donors are separate from the 175 new mouse donors scored. No additional independent recording source, human-trained or mixed-species study, synthetic pretraining comparison or morphology-input ablation was run. The nonlinear HNN study was limited to three donors. Long-window results concern physical models, not long-horizon learned voltage forecasts. The archive contains no sealed human test assets.

## Reproduce

Run at repository root. The default check uses committed data and requires no recordings or network.

```bash
bash phase18/run.sh verify
```

Use `bash phase18/run.sh replay` to restore the frozen public inputs by SHA-256, reuse the saved weights, simulate, score and regenerate the figure. Use `bash phase18/run.sh retrain` in a clean checkout for new training from the same seeds. An existing cache resumes completed donors and model seeds. Replays require network access on an empty cache, 80 GB free reserve, a C++ compiler, flock, curl and the simulator and ML environments from [env.sh](../env.sh). Full jobs stop on the project cutoff or a phase18/STOP file. The verification path is independent of this experiment gate.

The run used NEURON 8.2.7+, HNN-Core 0.5.1.dev0 with compiled mechanisms, h5py 3.16, NumPy 2.4.4, SciPy 1.17.1, pandas 3, scikit-learn 1.8, PyTorch 2.11 CPU execution, eFEL 5.7.34 and cma 4.4.0. Use a matching environment and set SIM and ML to the respective Python executables. The cache contains raw NWB files and temporary predictions. They are excluded from Git. The first extraction exposed a short recovery window, the newer NWB files used alternate unit symbols, a longer-run launcher initially passed a worker index as a configuration, and the first auxiliary-head launch disabled gradients. Each stopped before its affected result was scored and was rerun after correction. See [protocol amendments](PLAN.md).

The cached driver completed in 183 seconds in a separate archive, with the subsequent native-rate and cohort checks replayed separately. All 110 CSVs matched byte for byte, including three unchanged cached HNN grid logs. See [replay record](REPLAY.txt) and [comparison code](compare_replay.py). This verifies resumption, not a cold retrain. The local recording files are needed for `bash phase18/check_replay.sh` after extraction. Catalogue re-selection uses the original cached Allen metadata at `phase6/stress-v1/data/allen.json` with the [Phase 7 source URL and digest](../phase7/sources.json). The frozen panels suffice for replay.
