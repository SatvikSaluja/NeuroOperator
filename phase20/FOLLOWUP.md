# What went wrong with spike rendering?

The earlier comparison gave the renderer both the number and times of events. Its shape oracle also changed how the waveform was inserted. We repeated the test with a common renderer and then asked which fixes work using only measurements available before forecasting. These are [preregistered follow-ups G–I](PLAN.md) on historical development data. No independent confirmation is claimed.

## 1. Is the problem count, shape or timing?

Same default three-seed average and original fitting and scoring sweeps as [A](README.md). Every arm now uses the same seven-sample triangular taper and overwriting order. Recorded shape substitutes the nearest recorded crossing as the source, retaining the original fallback when none exists. True-count decoding forces the correct number of greedy peaks, including zero.

| What the renderer receives | Mouse RMSE mV / centered | Human RMSE mV / centered |
|---|---:|---:|
| No insertion | 5.768 / .457 | 8.339 / .665 |
| Predicted events and original template | 7.389 / .581 | 10.666 / .865 |
| Recorded count only | 6.966 / .547 | 9.857 / .792 |
| Recorded shape only | 7.308 / .575 | 10.883 / .877 |
| Recorded events including count | 3.756 / .298 | 5.967 / .464 |
| Recorded events and shape | 3.068 / .247 | 5.417 / .412 |

[All seeds and tolerances](decoder.csv) · [paired intervals](decoder_pairs.csv) · [replay and interventions](decoder.py). The earlier reported mouse shape penalty changed sign under this control. Neither shape-only interval excluded zero. With correct counts, changing just the timing still reduced mean RMSE by 3.21 and 3.89 mV, respectively. Those gains require recorded answers. On 12 isolated single-spike sweeps from 10 human subjects, shifting a recorded residual by ±1 ms still gave perfect F1 at ±1 ms while increasing MSE by 35.86 mV² on average. [Interior cases](interior.csv) · [50 kHz code](clockcheck.py)

Two predictive fixes failed. Averaging template corrections over the density gave 5.896 / .463 and 8.419 / .666. The [calibration-only optimal global scale](shrink.csv) on the greedy insertion was zero after clipping, so it suppressed all spikes. The original voltage head already estimates the full response. Adding a spike term can double count activity. We have not established that double counting is the unique cause.

## 2. Was prediction chronological?

The original assisted task supplied three disjoint fitting sweeps in hash order. **73/92 mouse and 23/34 human queries had at least one later fitting trace.** This is valid for an unordered calibration task. It would leak future observations in an online benchmark. No scored trace was its own fitting input. We kept that task and added a rolling evaluation. After the first three recordings, every eligible sweep was predicted using only the three immediately preceding eligible responses, requested current and measured query baseline. Measured responses become available after each prediction. This is one-step forecasting, not free-running simulation. [Support IDs](online_trials.csv) · [mouse clocks](mouse_clock.csv) · [human clocks](clock.csv) · [order code](order.py)

Timestamps strictly increased for all 46 mouse and 17 human evaluation donors. Of 96 mouse training donors, 69 had ties, requiring sweep-ID order. A monotone stimulus schedule may give adjacent responses similar properties. These data cannot establish a causal role for a specific biological state.

On all eligible steps including initial trials, a simple logistic model using the preceding count and current plus present current, prestep mean and SD gave donor-averaged Brier scores .083 and .140. Adding sweep rank worsened these to .118 and .166. Summarizing the cell's response history with rank obtained .097 and .107. The original .118 mouse score weighted individual sweeps. The matched three-response experiment below uses a different panel of queries. [All memory probes](memory.csv) · [contrasts](memory_pairs.csv) · [code](memory.py)

A separate repeat-only correction replaces random leave-one-out references that can include future sweeps. On 412 queries with an earlier same-current trial, a uniformly sampled earlier sweep gave 4.132 mV, the last gave 3.975 and the earlier mean gave 3.924. Their respective timing F1 scores at ±2 ms were .351, .403 and .246. [Strictly earlier controls](prior_only.csv)

## 3. What improved on the rolling task?

![Timing tolerance comparison](tolerances.png)

The frozen neural voltage baseline uses the MSE model and gets a separate event list from the multitask model. The original peak decoder selects the highest remaining bin, suppressing centers within 2 ms. The [window decoder](window.py) uses dynamic programming to choose disjoint nine-bin windows maximizing total forecast mass for the same event count. This changes spacing as well as the objective. It does not directly optimize expected F1. No retraining or query spikes are needed.

| Rolling forecast | Mouse, 749 queries | Human, 133 queries |
|---|---:|---:|
| Neural voltage RMSE mV / centered | 5.625 / .409 | 8.529 / .627 |
| Original rendered waveform RMSE mV / centered | 7.760 / .581 | 11.354 / .888 |
| Full forest voltage RMSE mV / centered | 6.243 / .446 | 9.265 / .676 |
| Neural peak event F1, pooled ±2 ms | .215 | .165 |
| Neural window event F1, pooled ±2 ms | .269 | .229 |
| Change, 95% paired donor bootstrap | +.053 [.033, .078] | +.065 [.021, .107] |
| Full forest window event F1, pooled ±2 ms | .289 | .243 |

[All model results](online.csv) · [paired comparisons](online_pairs.csv) · [training](online.py) · [tolerance plot](compare.py). ExtraTrees used 64 trees per seed and previous-response summaries. The six fits used only the training donors. The full forest's occurrence Brier improved from .088 to .062 in mice and .117 to .061 in humans, with the human difference interval spanning zero. The **joint criterion failed** because voltage error increased. Passive RC also beat the frozen MSE model on human rolling RMSE (8.343 mV, centered .617).

We crossed count source, timing distribution and decoder. Holding the window decoder constant, the forest advantage shrank to +.020 [−.044, .084] and +.014 [−.053, .090]. There is no clear evidence the forest is needed for this gain. Codes denote count and density source (N neural or F forest), followed by G greedy or W window. [Eight combinations](cross.csv) · [paired comparisons](cross_pairs.csv) · [implementation](cross.py)

**Limits.** Neural window decoding improved pooled ±2 ms F1 in all three rolling seeds. At ±0.5 ms it fell from .105 to .081 in mice and stayed at .065 in humans. Both neural decoders overpredicted counts, with 711 versus 524 recorded mouse events and 223 versus 178 human events. Across the original fixed human queries, pooled F1 was unchanged at .253, while donor-averaged F1 fell from .236 to .183. Only nine rolling human queries were more than 20 pA from every fitting current. Results do not establish extrapolation.

Pooled F1 uses total one-to-one matches divided by half the total predicted and observed counts. Donor scores instead average defined trial F1 within donor before averaging donors. Double silence is undefined. In G, differences use donors with both scores defined, so comparisons with different support can differ from differences of table averages. H and I resample intact donor blocks for pooled F1. We report 172 decoder, 48 memory, 308 online and 672 crossed contrast rows, plus two nonreference repeat contrasts. These include repeated, dependent and subgroup comparisons without multiplicity adjustment.

## Reuse and verification

From the repository root, use the existing Phase 19 ML environment and import [forecast](forecast.py) with phase20 on the Python path. Pass three past currents in nA, a (3,128) voltage array in mV, one positive query current in nA and the 15 prestep samples in mV. Data use 2 kHz and command onset at bin 16. The returned voltage mean and separate event bins are different predictions. The mean waveform missed every spike. The event list must not be cited as its threshold crossings.

Run `bash phase20/run.sh` for offline verification. With cached data, `source env.sh && "$ML" phase20/recheck.py` checks the packaged predictor and uses maximum bipartite matching on recorded crossings. [Independent check](recheck.py) · [offline tests](verify.py). The stricter reader preserves donor IDs as strings throughout. Chunked type inference initially split one mouse donor into multiple groups when reading the combined CSV for verification. The original in-memory scores were unchanged. The first timestamp reader and the empty-event renderer shortcut were corrected before a complete H run. The original G1 audit used the same input-feature implementation for its parity check. The packaged replay independently reconstructs rolling inputs, with the same feature function.
