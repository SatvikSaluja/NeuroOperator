# NeuroOperator

**When does more training data improve spike prediction?**

On a simulated HNN-Core layer 5 pyramidal cell, increasing training diversity from 64 to 512 parameter profiles **hurt** prediction after 200 updates and **helped** after 2,400. The same pretrained GRU architecture and three seeds were used throughout.

![Voltage and spike errors at both training budgets](phase8/depth.png)

On 128 new profiles with four input types each, longer training alone reduced voltage RMSE from **13.33 to 8.07 mV**. Adding more profiles at that budget reduced it further to **7.35 mV**. Mean-removed relative error fell from **0.699 to 0.385** overall. Spike F1 rose from **0.464 to 0.909** at ±1 ms.

[Preregistered design](phase8/DEPTH.md) · [Paired intervals](phase8/depth_pairs.csv) · [All seeds and inputs](phase8/depth_scores.csv) · [Three final models](phase8/l5_weights.pt)

[Results and methods](phase8/) · [Claim ledger](phase8/CLAIMS.md) · [Failure catalogue](FAULTS.md) · [Independent audit](AUDIT_PHASE7.md)

## What the evidence supports

| Claim | Verdict |
|---|---|
| Retaining recurrent state helps voltage prediction | On 96 additional profiles, carrying state reduced RMSE by 1.88 mV and centered relative error by 0.102. Resetting the same carry-trained network cost 3.35 mV. [Controls](phase8/replica_pairs.csv) |
| Adapting to L5 examples helps on held-out simulated profiles | Supported. Synthetic L5 RMSE fell from 32.51 to 13.79 mV. Centered relative error fell from 3.189 to .729. |
| A universal coupling threshold predicts failure | Unsupported. The estimated crossing changed with the measurement window. |
| Composition can save CPU time | Supported in a limited comparison. On six 128-cell schedules, 53–55 ms versus 347–353 ms for the coarse 10-step/ms solver. Finer solvers were more accurate. |
| Composition improves gain recovery over the solver | Unsupported on the six inverse cases. |
| Simulation pretraining improves human spike prediction | Unsupported in the exploratory Allen onset study. |

![CPU cost and voltage error by network size](phase8/cost.png)

## Limitations we found ourselves

The human study used eight fitting and eight held-out donors. Both fitted GRUs missed all 38 observed spikes across 229 step onsets, despite RMSE of 4.60 mV after fine-tuning and 4.50 mV from scratch (centered relative errors .841 and .717). Spike F1 was zero at ±1 ms among evaluable donors. Only 56 ms after each step was scored. The corrected extraction reused previously evaluated donors.

These L5 profiles vary parameters within one cell template. The new results concern 64 ms single-cell simulations. The intervals resample parameter profiles and condition on three trained seeds. In the separate [scratch memory controls](phase8/replica_scores.csv), two of three seeds had zero spike F1 despite improved voltage RMSE. A sodium gain probe also decoded an explicit input from untrained states, and a [hidden-state intervention](phase8/switch_pairs.csv) failed to beat predicting no change.

The inverse grid was too coarse to resolve uncertainty. The state edit tests one direction, and its failure cannot establish what every model learns. [Reviewer checks](phase8/REVIEW.md) · [Human data](phase7/) · [Earlier dipole benchmark](https://satviksaluja.github.io/NeuroOperator/) · [Study guide](NeuroOperator-Guide.md)

## Reproduce

```bash
bash install.sh
bash phase8/reproduce_depth.sh  # new L5 experiments from locked inputs
bash phase8/run.sh  # earlier studies
# Compares regenerated tables with the archive. Timing varies by machine.
```
