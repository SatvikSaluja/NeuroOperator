# Which neuronal measurements support reliable inference?

A reconstructed trace can place many estimated voltages inside a gap. Treating every estimate as an independent electrode reading changed both gain estimates and reported confidence in a controlled simulation. [Study overview](https://satviksaluja.github.io/NeuroOperator/) · [Glossary](GLOSSARY.md) · [Mathematical novelty](NOVELTY.md) · [Review status](review/README.md)

## Run the synthetic demonstration

Use Linux, Python 3.12 and g++. From the repository root in a fresh environment run

```bash
python3 -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r validation/requirements.txt
bash validation/run.sh
```

One CPU thread trains a fresh directional model on 32 synthetic neurons, scores eight held-out traces and checks predictions against [reference values](results/demo.json). Replacing the hidden values with NaNs must preserve the input features. A second network trains the point architecture on the same training traces. The smoke test checks that their posteriors differ, tests normalization and spectral padding, and rejects stale, malformed and damaged cache entries. This small training exercise has different weights and scope from the full ensemble comparison.

### Full public control replay

Run `bash validation/controls.sh` in the same environment. It recreates the simulator bank and all 10,000 paired draws at **both** noise levels for measured sparse, measured dense, overweighted sparse and cubic Hermite interpolation. A separate implementation rebuilds the random observation indices and uses direct squared residuals. It checks all published summary columns for those controls overall and by drive, covering 80,000 method evaluations. No checkpoint or recording download is needed. Run `python validation/verify.py` for the cross-table and blind-kit checks.

The [review record](review/README.md) documents the historical eligibility screen, synthetic scoring checks and power sensitivity. The proposed external evaluation remains closed.

## Evidence and version map

| Study | Inputs and sampling unit | What readers can verify |
|---|---|---|
| Historical forecast, phase 26 | 19 historical L5 aspiny identifiers, 291 overlapping queries. Three prior measured responses per query. Resample whole identifiers. | [Forecast contrasts](results/primary.csv), [sampling](results/sampling.csv), [refinement checks](results/rates.csv) and [methods](https://satviksaluja.github.io/NeuroOperator/guide.html#ch3) |
| Directional reconstruction, 13d2a70 | Hidden voltage, mean CRPS per historical key or synthetic profile. Matched point control. | [Architecture](directional.py), [20 original tests](results/history.csv), [latency](results/latency_summary.csv) |
| Simulation campaign, 5aeba5f | 10,000 independent draws with replacement from 49 gain pairs × 3 drives. Reuse the same masks and normal draws at both noise levels. | [Reference](results/reference.csv), [likelihood](posterior.py), [distribution shifts](results/shift.csv) |
| Internal audit, 9d60bb4 | Frozen statistical contrasts, including a separate continuous-gain reconstruction benchmark with 10,000 profiles and 1,000 simulated HNN profiles from one template | [60 comparisons](results/claims.csv). Differences are first minus second. Coverage is a fraction. Historical contrast intervals use 99.75% confidence and a separate promotion rule. |
| Diagnostic extension | Same discrete draws. Retrospective analyses, conditional on the fitted models. | [Reduction code](analyze.py) and [definitions](GLOSSARY.md) |

The identifiers above record local research revisions. This public snapshot contains selected sources, a synthetic fixture and aggregate tables. Original mixed-training checkpoints, raw recordings and per-trial logs stay local. The technical guide includes historical lab commands for those worktrees. Use the portable commands here for this release.

## Biological timing and detection

[Zero of the 291 shifted L5 queries passed the strict independent timestamp-order check.](results/order_check.csv) Acquisition indices supplied order where times tied. This retrospective comparison depends on that assumption. The count intervention changed features in both training and prediction. Its causal interpretation is limited to the tested pipeline.

At 2 kHz the archived raw grid retained 251/549 zero crossings. Filtering before subsampling gave 106. In the common 63 ms comparison 250/547 crossings survived and the waveform detector matched 375/547 consensus peaks. The two windows have different endpoints. At 5 kHz all 547 consensus peaks matched within 1 ms, while the upper limit on excess forecast MAE was 0.105, above the 0.05 margin. The figure shows the common window, with family-adjusted intervals for the forecast difference. [Archived events](results/events.csv)

![Three views of sampling loss](results/biology.png)

Replacing only historical counts with higher-rate counts met the 0.05 noninferiority margin versus full 10 kHz history. The difference was −0.010 with adjusted interval [−0.033, 0.015]. The learned correction versus simple peak detection gave −0.040 [−0.093, 0.002]. The latter comparison remains inconclusive.

## Costs and failed hypotheses

| Model | Parameters per network | Peak training process RSS, largest of five Linux runs | Warm single trace | Batch 16 per trace |
|---|---:|---:|---:|---:|
| A10 | 19,014 | 549.6 MiB | 32.78 ms | 27.88 ms |
| Point | 18,714 | 549.9 MiB | 16.24 ms | 14.08 ms |

[Raw repeat timings](results/latency.csv) and [five-seed training records](results/training.csv) give the source for this table. Warm times are medians of five calls on the first example or first 16 development examples. RSS is the maximum process reading in KiB divided by 1024. One-thread inference includes features, five networks and marginal calibration. Training RSS includes interpreter overhead. The timing fixture has only 16 examples. A10 lost on both speed and mean CRPS there. On historical L5 it improved CRPS versus trees by 5.61%, below the 10% target, with three favorable seeds out of five. This explains the failed C01 status despite an interval below zero. All 20 comparisons were required and 12 passed.

* Feedback changed only 6/128 choices in the local adaptive design study. Recovery superiority remained inconclusive.
* Perfect spike F1 in the 32-profile fitting study coincided with 0/32 fits meeting the stringent normalized gain criterion.
* Consistency correction worsened HH crossing MAE from 0.509 to 0.749 even as heat-equation MAE improved.
* The point model beat A10 on 8,326/10,000 continuous-gain HH reconstruction profiles. A10 led under 90% deletion, where both errors exceeded 2.7 mV.
* The coverage and error trade-off for tempering is reported alongside the posterior controls below.

## Full local workflow

With authorized original weights run `bash validation/full.sh WEIGHTS_DIRECTORY CACHE_DIRECTORY` from the root. To reduce existing verified batches supply only CACHE_DIRECTORY. Set PYTHON to an absolute interpreter path if needed. [Settings](settings.py) centralizes paths. The full run stores normalized log probabilities for every draw, noise, method and candidate. Each 32-profile batch validates its IDs, dimensions, finite values, normalization, checksum and configuration fingerprint before reuse. A change in source, model, environment fingerprint or protocol triggers regeneration. Reduction checks the original six methods at both noise levels against the archived aggregates. The two likelihood controls multiply the sparse log likelihood by 3176/m or the filled A10 log likelihood by m/3176, where m counts true measurements. Neither scalar operation models full covariance.

## Does the loss function change the answer?

The follow-up replay regenerated 313 batches and checked all 120,000 original method × trial × noise rows for gain MAE, posterior mass, inclusion and negative log probability of truth. The overweighted sparse control adds another 20,000 evaluations. The archived checkpoints supplied both five-member networks. The portable inference implementation matched the first full 32-profile batch across all seven methods and both noise levels.

| 3 mV condition | Mean estimator MAE | Median estimator MAE | Mean estimator MSE | Coverage | Assigned mass |
|---|---:|---:|---:|---:|---:|
| Sparse | 0.002962 | 0.002385 | 0.00011136 | 99.35% | 99.43% |
| Overweighted sparse | 0.002404 | 0.002382 | 0.00014292 | 96.00% | 99.94% |
| A10 filled | 0.005701 | 0.005692 | 0.00052766 | 91.78% | 99.95% |
| Tempered A10 | 0.006069 | 0.005692 | 0.00046581 | 95.47% | 99.42% |

The original 92.5% relative increase concerns MAE of the posterior mean. For absolute error the coordinatewise posterior median is the Bayes action. Under that comparison A10 error was about 139% higher than sparse in this same sample. Overweighting genuine measurements preserved likelihood ranking but worsened squared error and coverage. This control isolates the effect of concentration on sparse inference. The A10 comparison also changes the estimated waveform and error dependence.

Median per-trial error was zero at reported precision in both main arms. The 99th percentile was 0.12492 for A10 and 0.04960 for sparse. At drive 7, A10 covered 86.01% of true pairs and assigned 99.90% mean posterior mass. At 11 and 15 coverage reached 93.72% and 95.61%. The plots show percentages rounded to whole numbers. Group uncertainty is descriptive and estimates can be unstable near the boundaries.

![Coverage failures by gain and drive](results/grid.png)

[Group sizes and standard errors](results/grid.csv) · [Both noise levels, both estimators, tail risks and all seven controls](results/posterior.csv)

Each row in the full table averages over profiles, with a separate all-drives row. The columns mae and mse use the posterior mean. The median-prefixed columns use coordinatewise posterior medians. Tail summaries use per-trial mean absolute gain error from the posterior mean. Columns above_025 and above_050 report exceedance fractions with an added 1e-8 numerical tolerance. These exploratory comparisons leave the original preregistered decisions intact.

### How uncertain are the comparisons?

[Paired differences](results/paired.csv) subtract sparse scores from A10 within each trial. At 3 mV the posterior-median MAE difference was +0.0033075 with a pointwise 95% interval of 0.0029274 to 0.0037125. Using posterior means, 240 cases worsened by over 0.05 and 14 improved by over 0.05. Those counts compare paired errors directly. The above_050 field in the main table counts single-arm errors. Each interval uses 10,000 percentile resamples of whole paired profiles, overall or inside a drive group. These retrospective intervals are unadjusted. The original [multiplicity-adjusted comparisons](results/claims.csv) remain separate.

The [gain grid](results/grid.csv) now includes pointwise 95% Wilson intervals on coverage. For example, observing all 61 successes still gives a lower bound near 94.1%. A zero estimated standard error at a boundary does not establish certainty.
