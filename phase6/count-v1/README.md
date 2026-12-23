# How much of the training benefit comes from spike counts?

The new models used the number of delivered spikes recorded in the **training** circuit, without using that circuit’s exact spike times. On 256 new mixed eight-cell rings, replacing isolated event donors with count-matched donors reduced mean voltage RMSE by **0.186 mV** (95% paired interval 0.099 to 0.277). This change helped 144 of 256 schedules. Its magnitude is small relative to the remaining error.

[Design](plan.md) · [Paired differences](paired.csv) · [Seed and cell-type measures](seed.csv) · [Case data](cases.csv)

| Training inputs | Standard mV | Spike F1 | Stress mV | Stress F1 |
|---|---:|---:|---:|---:|
| External only | 11.176 | .839 | 11.497 | .830 |
| Isolated donors | 11.131 | .838 | 11.323 | .835 |
| Count-matched isolated donors | 10.944 | .847 | 11.121 | .843 |
| Uniform times with matched counts | 10.860 | .848 | 11.045 | .845 |
| Shuffled pair events | 10.924 | .847 | 11.149 | .840 |
| Original pair events | 10.832 | .851 | 10.974 | .848 |

The two new arms match the count in each channel of the shuffled pair training condition. Each uses 384 stimuli per cell type and the same three seeds, optimizer and 12 fine-tuning epochs as the prior controls. Counts refer to events delivered within the 64 ms simulation. In one arm we chose isolated spike trains with the required count independently by source cell type, excluding the target schedule. All 768 channels had eligible donors. The other arm samples distinct times uniformly among deliverable bins. Both require training statistics from coupled simulations. Neither is a fully isolated training procedure. All arms use their own predictions for feedback at test time. Stress increases conductance by 50% and doubles the delay in bins.

The count-matched arm differed from shuffled pair events by +0.021 mV (−0.052 to +0.093), and from uniform times by +0.085 (−0.012 to +0.176). These exploratory intervals do not establish equivalence. Resampling also changes which donor train is used and breaks some correlations between channels. The results support a useful role for the count distribution but do not identify it as the only relevant property. Even uniformly timed training events retain realistic counts. The separate [timing intervention](intervention.md) tests whether changing the events of a specific query changes its biophysical response.

## Numerical checks

The single-precision online calculation exceeded the pre-existing 0.01 mV replay tolerance on two of 8,192 samples in one comparison (maximum 0.01121 mV). [Failure log](float32-failure.log). We switched inference to double precision for all conditions, separated caches and kept both the tolerance and exact spike-bin check. The maximum discrepancy over the final replay checks was below 4 × 10⁻¹¹ mV. Networks were trained in single precision. The original historical model evaluation retains its default precision. Only the double-precision results enter the table. The [training ledger](ledger.jsonl) records separate runs.

Run `bash phase6/count.sh` at repository root after setup. Use the locked configurations with their corresponding cache directories.

## Training-time variation and query-time information

On 512 independent open-loop pairs, redistributing the input times while preserving counts and weights changed the numerical voltages by **21.72 mV RMS**. Relative to the RMS of the original voltage after centering each trace, that change was 0.882 (95% schedule bootstrap interval 0.863–0.901). For this assay, a separate isolated donor simulation produced the exogenous events. Its mean cost was 31.1 ms per pair. The timing comparison does not use recurrent spikes from the target trajectory.

Across six arms, predictions captured 83–84% of the true change in RMS magnitude. Relative L2 error on the response difference ranged from .551 to .563. A prediction unchanged by the intervention would score 1.0. The uniform-timing training arm reached .555 and the original paired training arm .552. Every arm still received the actual input times for each query. Successful training with randomized times does not imply that input times can safely be discarded at inference.

[Intervention summary](intervention.csv) · [Paired response errors](effect.csv) · [Seed results](effect_seed.csv)

## Small timing changes

We delayed the same incoming events on the first 256 timing schedules. Late events were capped to preserve order and avoid merging. Background events were unchanged. Intervals resample complete schedules. The outcome is the change in voltage caused by moving the events, which is different from the accuracy of an individual predicted voltage trajectory.

| Requested delay | Mean realized delay | Reference change RMS | Matched model relative error | Predicted / true RMS |
|---:|---:|---:|---:|---:|
| 0.5 ms | 0.500 ms | 8.52 mV | .879 | .557 |
| 1 ms | 1.000 ms | 11.52 mV | .775 | .695 |
| 2 ms | 1.997 ms | 16.15 mV | .659 | .760 |
| 4 ms | 3.974 ms | 19.89 mV | .579 | .812 |

![Effect size and prediction error as delay increases](timing.png)

The matched model underestimated the magnitude most for the smallest perturbation. Its relative error at one 0.5 ms bin was .879 (95% interval .848 to .908), close to the unit error of predicting no change. This is a finite intervention on discretized inputs. It should not be interpreted as an infinitesimal derivative or as a measurement of a biological preparation.

[Delay design](delay.md) · [Reference changes](delays.csv) · [Two training controls](delay_effect.csv)

### Integration refinement

Keeping the 0.5 ms observation grid and donor events fixed, we repeated the smallest delay on the first 64 schedules at 40, 80, 160 and 320 integration steps/ms. The RMS changes were 9.14, 9.09, 8.88 and 8.81 mV. Relative waveform differences versus the 320-step effect were .441, .280 and .099. The aggregate effect magnitude is fairly stable, but the detailed temporal response at 40 steps/ms is sensitive to resolution. The finest run is a numerical reference, not a known exact solution. This limits interpretation of the model's small-delay response error. [First three grids](refinement.csv) · [Finest comparison](refinement320.csv)
