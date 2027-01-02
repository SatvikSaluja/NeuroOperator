# Which neuronal measurements support reliable inference?

A reconstructed trace can place many estimated voltages inside a gap. Treating every estimate as an independent electrode reading changed both gain estimates and reported confidence in a controlled simulation. [Study overview](https://satviksaluja.github.io/NeuroOperator/) · [Glossary](GLOSSARY.md) · [Mathematical novelty](NOVELTY.md) · [Review status](review/README.md)

## Run the synthetic demonstration

Use Linux, Python 3.12 and g++. From the repository root in a fresh environment run

```bash
python3 -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r validation/requirements.txt
bash validation/run.sh
```

One CPU thread trains a fresh directional model on 32 synthetic neurons, scores eight held-out traces and checks predictions against [reference values](results/demo.json). Replacing the hidden values with NaNs must preserve the input features. A separate posterior smoke test passes that same model to both network slots to test normalization, equality and rejection of stale or damaged batches. This small training exercise has different weights and scope from the full ensemble comparison.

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
| Point | 18,714 | 549.5 MiB | 16.24 ms | 14.08 ms |

One-thread inference includes features, five networks and marginal calibration. Training RSS includes interpreter overhead. The timing fixture has only 16 examples. A10 lost on both speed and mean CRPS there. On historical L5 it improved CRPS versus trees by 5.61%, below the 10% target, with three favorable seeds out of five. This explains the failed C01 status despite an interval below zero. All 20 comparisons were required and 12 passed.

* Feedback changed only 6/128 choices in the local adaptive design study. Recovery superiority remained inconclusive.
* Perfect spike F1 in the 32-profile fitting study coincided with 0/32 fits meeting the stringent normalized gain criterion.
* Consistency correction worsened HH crossing MAE from 0.509 to 0.749 even as heat-equation MAE improved.
* The point model beat A10 on 8,326/10,000 continuous-gain HH reconstruction profiles. A10 led under 90% deletion, where both errors exceeded 2.7 mV.
* The coverage and error trade-off for tempering is reported alongside the posterior controls below.

## Full local workflow

With authorized original weights run `bash validation/full.sh WEIGHTS_DIRECTORY CACHE_DIRECTORY` from the root. To reduce existing verified batches supply only CACHE_DIRECTORY. Set PYTHON to an absolute interpreter path if needed. [Settings](settings.py) centralizes paths. The full run stores normalized log probabilities for every draw, noise, method and candidate. Each 32-profile batch validates its IDs, dimensions, finite values, normalization, checksum and configuration fingerprint before reuse. A change in source, model, environment fingerprint or protocol triggers regeneration. Reduction checks the original six methods at both noise levels against the archived aggregates. The two likelihood controls multiply the sparse log likelihood by 3176/m or the filled A10 log likelihood by m/3176, where m counts true measurements. Neither scalar operation models full covariance.
