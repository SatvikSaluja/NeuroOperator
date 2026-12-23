# NeuroOperator

**How much of a neural simulator’s accuracy carries over to recorded neurons?**

On 128 held-out HNN-Core L5 profiles, a recurrent surrogate reached **3.50 mV RMSE, 0.187 mean-removed relative error and 0.983 spike F1** (±1 ms). At the same 7,200 updates, the constant learning rate gave 6.30 mV. Cosine decay made the difference. [Three-seed results](phase9/long_scores.csv) · [Paired comparisons](phase9/long_pairs.csv)

We tested transfer on [70 recordings](phase9/cells.csv) from Allen and two Patch-seq collections. The additional training reduced simulated voltage error by 4.12 mV. On recorded steps, mean RMSE went up slightly in each of seven groups. This follow-up was [exploratory](phase9/BRIDGE.md). [External comparisons](phase9/transfer_pairs.csv)

![Paired changes in accuracy and sensitivity to the measurement grid](phase9/transfer.png)

In ten Allen mouse L5 aspiny cells, sampling at 2 kHz retained **182 of 430** native 0 mV crossings. At 8 kHz it retained **424**. In ten human L5 spiny cells the 2 kHz grid retained all 124, yet the frozen surrogate missed every one. [Sampling audit](phase9/grid_summary.csv) · [Native spike scoring](phase9/sampling.csv)

[Integrity audit](integrity/) · [New study and limitations](phase9/) · [Earlier training study](phase8/DEPTH.md) · [Evidence index](phase9/CLAIMS.md) · [Previous findings](phase8/CLAIMS.md)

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

The earlier Phase 7 human study used eight fitting and eight held-out donors. Both fitted GRUs missed all 38 observed spikes across 229 step onsets, despite RMSE of 4.60 mV after fine-tuning and 4.50 mV from scratch (centered relative errors .841 and .717). Spike F1 was zero at ±1 ms among evaluable donors. Only 56 ms after each step was scored. The corrected extraction reused previously evaluated donors.

These L5 profiles vary parameters within one cell template. The new results concern 64 ms single-cell simulations. The intervals resample parameter profiles and condition on three trained seeds. In the separate [scratch memory controls](phase8/replica_scores.csv), two of three seeds had zero spike F1 despite improved voltage RMSE. A sodium gain probe also decoded an explicit input from untrained states, and a [hidden-state intervention](phase8/switch_pairs.csv) failed to beat predicting no change.

The inverse grid was too coarse to resolve uncertainty. The state edit tests one direction, and its failure cannot establish what every model learns. [Reviewer checks](phase8/REVIEW.md) · [Human data](phase7/) · [Earlier dipole benchmark](https://satviksaluja.github.io/NeuroOperator/) · [Study guide](NeuroOperator-Guide.md)

## Reproduce

```bash
bash install.sh
bash phase9/external.sh  # downloads NWB recordings and evaluates frozen models
bash phase9/replay.sh    # synthetic continuation from locked checkpoints
# Compares regenerated tables with the archive. Timing varies by machine.
```
