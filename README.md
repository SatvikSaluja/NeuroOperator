# NeuroOperator

**Can a model read out a circuit parameter and still predict the wrong response to changing it?**

In a synthetic L5 experiment, a linear probe decoded sodium gain from trained recurrent states with mean held-out R² **.797**. An untrained GRU scored **.998**. Both networks received gain as an input. When the model and simulator were both perturbed at 16 ms, the hidden edit increased response RMSE by 0.038 mV over predicting no change. All three seeds showed the same direction.

[Results and methods](phase8/) · [Claim ledger](phase8/CLAIMS.md) · [Failure catalogue](FAULTS.md) · [Independent audit](AUDIT_PHASE7.md)

## What the evidence supports

| Claim | Verdict |
|---|---|
| Recurrent memory helps at a fixed gradient horizon | Supported for raw error. Retaining state reduced RMSE by 1.58 mV [1.27, 1.89]. The centered relative error difference was inconclusive. |
| Adapting to L5 examples helps on held-out simulated profiles | Supported. Synthetic L5 RMSE fell from 32.51 to 13.79 mV. Centered relative error fell from 3.189 to .729. |
| A universal coupling threshold predicts failure | Unsupported. The estimated crossing changed with the measurement window. |
| Composition can save CPU time | Supported in a limited comparison. On six 128-cell schedules, 53–55 ms versus 347–353 ms for the coarse 10-step/ms solver. Finer solvers were more accurate. |
| Composition improves gain recovery over the solver | Unsupported on the six inverse cases. |
| Simulation pretraining improves human spike prediction | Unsupported in the exploratory Allen onset study. |

![CPU cost and voltage error by network size](phase8/cost.png)

## Limitations we found ourselves

The human study used eight fitting and eight held-out donors. Both fitted GRUs missed all 38 observed spikes across 229 step onsets, despite RMSE of 4.60 mV after fine-tuning and 4.50 mV from scratch (centered relative errors .841 and .717). Spike F1 was zero at ±1 ms among evaluable donors. Only 56 ms after each step was scored. The corrected extraction reused previously evaluated donors.

These L5 profiles vary parameters within one cell template. The memory comparison changed both training and inference policies. It does not isolate the effect of resetting a frozen model. The [independent replication](phase8/REPLICATION.md) is pending.

The inverse grid was too coarse to resolve uncertainty. The state edit tests one direction, and its failure cannot establish what every model learns. [Reviewer checks](phase8/REVIEW.md) · [Human data](phase7/) · [Earlier dipole benchmark](https://satviksaluja.github.io/NeuroOperator/) · [Study guide](NeuroOperator-Guide.md)

## Reproduce

```bash
bash install.sh
bash phase8/run.sh
# Compares regenerated tables with the archive. Timing varies by machine.
```
