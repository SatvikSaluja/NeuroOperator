# What training data helps learned neurons communicate?

**Training on incoming events improved predictions on unseen eight-cell rings. Preserving the original pairing between a training stimulus and its incoming event train gave no clear additional benefit.** On a separate cohort, events obtained entirely from isolated cells helped less than events drawn from coupled pairs.

[Original design](plan.md) · [First comparison](paired.csv) · [Follow-up design](extension.md) · [Second comparison](donor/paired.csv)

## Two independent tests

Each cohort contains 96 previously unseen schedules, each with an eight-cell alternating directed ring. The first assigns the same stimulus family to all eight cells with independent draws. The second interleaves four families across cells. We held the cell parameters and stimuli fixed for a second condition with 1.5× conductances and twice the delay in bins. These cohorts were drawn separately. Differences between cohorts cannot isolate the effect of stimulus diversity.

| Training | First RMSE / F1 | Mixed RMSE / F1 | Mixed stressed RMSE / F1 |
|---|---:|---:|---:|
| Original isolated GRUs | 11.76 / .826 | 11.71 / .835 | 12.76 / .799 |
| Solo fine-tuning | 10.66 / .850 | 10.58 / .859 | 11.59 / .830 |
| Matched pair events | 10.16 / .866 | 10.19 / .873 | 11.28 / .840 |
| Shuffled pair events | 10.24 / .860 | 10.19 / .871 | 11.28 / .837 |
| Independent isolated donors | — | 10.37 / .863 | 11.50 / .829 |

RMSE averages per-cell voltage errors in mV. Spike F1 matches within 1 ms. These are online predictions with no observed recurrent events at inference. Models start from three frozen GRU seeds for each of two cell types. We trained 24 additional models for 12 epochs each, using 384 examples per cell type per arm, identical target-cell stimuli, optimizers and shuffling. The unchanged model did not receive extra training. Simulation costs differ. Shuffled events require new response solves, and the isolated donor arm regenerated its donor voltages independently. No training example used an eight-cell network.

The matched arm takes incoming events from a coupled training pair. Replaying these events on uncoupled cells reproduced the training voltage arrays exactly. The shuffled arm rotates entire incoming event trains by one schedule before re-integrating the targets. This preserves their marginal distribution and disrupts schedule and family alignment. The donor arm uses the same rotation but takes crossings from isolated cells. We checked all 384 donor arrays against independently stored solo responses.

## Paired evidence

On the first cohort, solo fine-tuning already improved RMSE by 1.10 mV over the unchanged model. The planned matched-minus-solo contrast was **−0.501 mV** (95% interval −0.678 to −0.333), with lower errors on 71/96 schedules. Matched minus shuffled was −0.082 (−0.227 to +0.071). The latter difference was −0.005 (−0.135 to +0.123) on the mixed cohort. Neither comparison establishes equivalence.

On the second cohort, isolated donor minus solo was **−0.212 mV** (−0.394 to −0.028). Under stress it was −0.094 (−0.283 to +0.096). The isolated donor model had higher error than matched training by 0.181 mV (0.051 to 0.312) for standard coupling. Confidence intervals use 10,000 paired schedule bootstrap draws after averaging seeds. Each cohort has one planned primary endpoint. Other differences are exploratory.

![First cohort](effects.png)
![Mixed cohort](donor/effects.png)

The reference-events diagnostic supplies incoming spikes from the numerical solution. For matched training on the first cohort, mean error fell from 10.16 to 8.41 mV. Even correct events leave substantial voltage approximation error. The diagnostic cannot supply an inference speedup. The donor experiment also does not show which part of the event distribution matters. Isolated versus coupled donors differ in counts, timing and dependence on other inputs.

## Audit and reproduction

Run `bash phase6/feedback.sh` from the repository root after setup. It regenerates missing caches and fits, then checks both cohorts. See [seed metrics](seed.csv), [schedule errors](cases.csv), [mixed seed metrics](donor/seed.csv) and [mixed schedule errors](donor/cases.csv). The original direct scoring attempt started before all checkpoint files existed and was rerun after training. All 384 training pairs and 384 coupled test cases across cohorts and conditions matched direct event-list replays exactly.

The learned model advances in blocks, updating synaptic inputs from its own crossings. An independent full-sequence pass using the resulting events initially exceeded the prior 0.003 mV absolute tolerance on the new mixed cohort. Without changing forecasts, we logged maximum differences and used a diagnostic tolerance of 0.01 mV plus exact agreement of every spike bin. Maximum discrepancies were 0.002987 and 0.005009 mV in the [first](replay.csv) and [second](donor/replay.csv) audit. The prior default check remains in place for earlier studies. No schedules were discarded.
