# Training on timing interventions

[Prospective design](plan.md) · [Test means](summary.csv) · [Paired intervals](interval.csv) · [Resolution sensitivity](grids.csv) · [Seed results](seed.csv)

Given the same background current and synaptic input, delay the incoming donor spikes by one recording bin (0.5 ms), moving events earlier than that requested destination only when required to avoid truncation or merging. Denote the baseline and delayed voltage errors by e₀ and e₁. Both training arms minimize the mean squared waveform error over both conditions. The difference arm additionally minimizes mean squared **e₁ − e₀**, giving the two objectives equal weight. This targets prediction of a discrete finite change.

Both models start from the same coupled-pair checkpoints and see identical paired examples in the same order for each seed. The frozen model provides a control for additional exposure. Each fine-tuning run used 384 donor-target schedules for 16 epochs, 24 updates per epoch. All models receive the externally supplied events in the open-loop assay. On the separate ring cohort they generate their own recurrent events online.

The main endpoint is the norm of the error in the voltage change divided by the norm of the true change, pooled across the 192 test cases, cell types and times. We average the three seed scores and bootstrap whole schedules. A model predicting no change scores 1. The finer-grid comparison reruns the target cells at 160 instead of 40 steps/ms, retaining the same donor events and output grid. The closed-loop endpoint is average per-cell voltage RMSE on 96 new eight-cell rings.

### Run record

The original ring generator also read the separate paired-test count, producing ring IDs 96–167 in addition to the prespecified IDs 0–95. We fixed the generator to read the ring count and retained the 72 extra simulations locally under data/excess. They were never scored or used to fit models. The manifest describes only the protocol data and model artifacts. Use `bash phase6/delta.sh` to reproduce the specified cohorts from the repository root. All results are simulated.

## Results

| Training | Relative change error | Change RMS ratio | Open-loop mV | Ring mV |
|---|---:|---:|---:|---:|
| Frozen | .887 | .613 | 8.409 | 10.776 |
| Waveform loss | .848 | .665 | 7.587 | 10.062 |
| Waveform + difference loss | .837 | .650 | 7.757 | 10.260 |

The planned difference-minus-waveform comparison was −.0109 (95% interval −.0264 to +.0050). There is no clear improvement. The finer reference gave −.0098 (−.0245 to +.0052). The two numerical grids themselves differed by .450 in relative intervention norm, so the fine temporal shape is resolution-sensitive. The grid audit uses a second bootstrap seed for both grids, explaining small differences in interval endpoints.

Adding the term increased ordinary waveform RMSE by .170 mV (95% interval .100 to .239) and ring RMSE by .198 mV (.081 to .315). Both arms improved on the frozen model's ring error, so assigning the full gain to the additional loss would be misleading. This result applies to the chosen equal weight and paired one-bin shift. It does not rule out other approaches to sensitivity learning.
