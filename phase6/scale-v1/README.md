# Scaling transfer from pairs to 16-cell rings

[Design](plan.md) · [Calibration design](reliability.md) · [Seed metrics](seed.csv) · [Paired results](paired.csv) · [Risk bounds](coverage.csv) · [Screening](screen.csv)

The test circuit is a directed ring alternating layer 2 pyramidal and basket neurons, with one outgoing edge per cell. Each of 128 test schedules combines four stimulus families. Each simulation covers 64 ms, with somatic voltage recorded every 0.5 ms. The 16-cell experiment increases the number of nodes at fixed degree. It cannot establish scalability to dense HNN networks.

We started from the original isolated GRUs and fine-tuned each cell type on isolated responses or on responses with incoming events recorded from training pairs. Training used either the first 384 schedules repeated four times per epoch, or 1,536 distinct schedules. All four arms received 576 optimizer steps per seed. Tests used only predicted events for online coupling. Exact incoming events from the numerical reference enter the forced diagnostic. The reference was independently replayed by supplying its events as external inputs. The model audit compared stateful prediction against the same network rerun on its own complete input sequence. Evaluation used double precision.

Reliability uses a separate 128-schedule calibration cohort and the three matched 1,536-schedule models, chosen in advance. The mean of the three closed-loop trajectories is scored after simulation. The experiment asks how well disagreement flags risky schedules and predicts a 90% upper bound on **mean per-cell voltage RMSE**. This is a scalar bound, not a simultaneous prediction interval for every cell. We apply it without recalibration to the same test inputs at 1.5 times coupling strength and double the delay in bins. No exchangeability guarantee applies under that intervention.

After repository setup use `bash phase6/continue.sh` to regenerate the count, timing, scaling and calibration studies. Use `python3 phase6/progress.py` for a read-only status check. Run one copy of the pipeline. Completed per-simulation and per-model caches are reused. An interruption within a fit restarts that fit. Avoid changing protocol or code while reusing a cache. Use a separate run ID for a new experiment.

## Prediction on 128 unseen rings

| Fine-tuning | Online mV | Spike F1 | Forced mV | Ignore edges mV |
|---|---:|---:|---:|---:|
| None | 12.118 | .813 | 9.861 | 17.006 |
| Solo 384 | 9.677 | .884 | 7.627 | 16.993 |
| Matched 384 | 9.468 | .888 | 7.403 | 16.917 |
| Solo 1,536 | 9.697 | .878 | 7.546 | 16.900 |
| Matched 1,536 | 9.351 | .887 | 7.282 | 16.789 |

The planned contrast was **−0.117 mV** for 1,536 versus 384 matched schedules (95% paired bootstrap interval −0.231 to −0.004). Increasing diversity helped on 74/128 schedules. Its effect was small and the interval narrowly excludes zero. Spike timing F1 was essentially unchanged. The unadapted control is substantially worse, but comparing it directly to the best adapted model conflates input distribution, additional optimization and data volume. No claims of high-fidelity replacement follow from this comparison.

![Paired schedule changes](comparisons.png)

## Reliability and selective prediction

Averaging three closed-loop forecasts after each had independently generated its own feedback reduced voltage RMSE from 9.351 to **8.878 mV**. F1 changed from .887 to .885. Under shifted coupling, mean per-seed RMSE was 9.880 and ensemble RMSE was 9.312 mV. The ensemble costs three model rollouts and its average is not itself a self-consistent circuit trajectory.

| Coupling | Disagreement vs error, Spearman ρ | Lower-disagreement half RMSE | Constant coverage / bound | Scaled coverage / bound |
|---|---:|---:|---:|---:|
| Standard | .325 | 8.442 mV | 83.6% / 10.51 mV | 85.2% / 11.24 mV |
| Stronger and delayed | .442 | 8.823 mV | 73.4% / 10.51 mV | 89.8% / 12.55 mV |

Filtering to half the cases using predicted disagreement reduced average error by 0.437 mV (95% bootstrap interval 0.100–0.727) under standard coupling. This is a ranking result. Neither standard-cohort upper bound reached nominal 90% coverage on this sample. Scaling improved coverage under shift by widening the average bound, and its 90th-percentile pinball loss worsened from .473 to .497. The shift result cannot establish a coverage guarantee. [All schedule errors and bounds](risk.csv)

## Additional training or more distinct stimuli?

The [follow-up](duration.md) kept the 384 training schedules fixed and varied how often the optimizer saw them. With matched inputs, increasing updates from 144 to 576 reduced error from 10.882 to 9.468 mV (change −1.414, paired 95% interval −1.540 to −1.285). Spike F1 rose from .844 to .888. With solo inputs, error fell from 11.056 to 9.677 mV. These exploratory improvements are much larger than the 0.117 mV change from quadrupling diversity at fixed updates. The test cohort had already been examined. This comparison changes the number of updates and the learning-rate progression per update together. It does not establish an optimal training budget. [Duration estimates](duration.csv)
