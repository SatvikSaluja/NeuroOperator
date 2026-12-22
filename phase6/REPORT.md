# Can individually trained cells reproduce a recurrent circuit?

**Phase VI • simulation study • December 22, 2026**

[Interactive traces](cells-v1/index.html) · [Measured results](cells-v1/) · [Design](protocol.md) · [Run instructions](README.md)

## Abstract

A gated recurrent unit (GRU) trained separately on two HNN-Core cell templates captured part of the effect of recurrent feedback in previously unseen circuits. On 48 paired schedules, using its own predicted spikes reduced mean voltage error from 16.70 to 12.01 mV relative to ignoring connections. Disconnected error was 9.22 mV. Across a held-out excitability sweep, the model missed nearly all spike times just above firing threshold. Composition helped on average and remains unreliable near threshold.

## Question and methods

Earlier phases corrected an already integrated cortical dipole. Here each model predicts somatic voltage directly from injected current, known conductance inputs, gain parameters and elapsed time. The scientific motivation comes from [NOBLE](https://arxiv.org/abs/2611.06933), which investigates conditioning on neuronal properties. This experiment uses synthetic HNN-Core voltage traces and explicit synaptic coupling. It is an independent adaptation, with no claim of reproducing NOBLE or establishing novelty.

The NEURON reference integrates layer 2 pyramidal (E) and basket (I) templates at 37 °C with a 0.025 ms step. Each 64 ms recording contains 128 samples. Inputs include step, ramp, noisy and synaptically driven currents. Events activate Exp2Syn at the soma. All four gain multipliers vary independently. Two scale AMPA and GABA-A event weights. Two scale maximal soma sodium and potassium conductances. The model sees kernels computed from input events without access to the resulting membrane trajectory.

Each cell type uses 512 training cases, 96 validation, 96 calibration and 128 ordinary test cases. The models minimize voltage MSE for 40 epochs, retaining the lowest validation MSE checkpoint. We trained 3 seeds per main architecture, with 18 additional single-seed controls for 42 fits overall. Width and epochs are shared, but parameter counts differ. The FNO mixes 20 modes in three spectral blocks. DeepONet uses a stimulus branch and a time-coordinate trunk. The causal temporal convolutional network (TCN) and GRU can run in feedback loops, so only these two enter the circuit comparison.

## Single-cell accuracy

Mean per-trace voltage RMSE in mV and mean of seed-level spike F1 scores. Spikes are upward zero crossings matched one to one within 1 ms. Timing errors condition on successful matches. The mean-trace control predicts no spikes.

| Model | E RMSE | I RMSE | E F1 | I F1 |
|---|---:|---:|---:|---:|
| Training mean | 27.67 | 20.73 | 0 | 0 |
| DeepONet | 24.67 | 19.17 | .250 | .067 |
| FNO | 19.37 | 14.87 | .595 | .433 |
| TCN | 14.90 | 12.52 | .735 | .564 |
| GRU | 11.69 | 8.67 | .903 | .776 |

The GRU's matched spike timing MAE was 0.259 ms for E and 0.177 ms for I. The held-out layer 5 pyramidal template exposed a larger limitation. GRU error was 31.61 mV and F1 was .126 on 48 schedules. No morphology features were provided. The layer 5 basket template yielded identical traces to its layer 2 counterpart, so that comparison serves only as a consistency check.

A separate exploratory sweep used bisection to bracket the first sampled spike for 16 fresh configurations per type under a fixed 50 ms current pulse. At 2% above the estimated current threshold all 16 basket cells fired. Each GRU seed predicted zero basket spikes. For pyramidal cells, seeds 11, 29 and 67 matched 2, 0 and 0 of 16 first spikes respectively. At the strong pyramidal drive all three matched 64/64 spikes. The threshold sweep uses simulator measurements for stratification and stimulus construction only. [Threshold experiment](cells-v1/threshold.csv) · [Firing regimes](cells-v1/spike_mean.csv) · [Held-out stimulus ablations](cells-v1/regime.csv)

## Closed-loop transfer

Each cell sends a spike event to its successor in a directed alternating ring. The synapse is excitatory for pyramidal sources and inhibitory for basket sources. A crossing recorded at the end of bin t affects bin t+4, a separation of 2 ms between bin starts and 1.5 ms from detection to delivery. We used the same rule for both solvers. This sampled coupling convention is a deliberately reduced network benchmark. The 24-cell Jones network remains a different experiment.

All 48 pair schedules are absent from training. Four-cell rings reuse the first two cells' drives. Reported errors average over cells, then independent schedules and initializations. Each bootstrap draw resamples complete schedules after averaging seeds. Negative differences favor feedback. Intervals are descriptive 95% intervals from 4,000 draws.

| GRU condition | E–I pair | Four cells |
|---|---:|---:|
| Independent cells against disconnected reference | 9.22 | 9.33 |
| Ignore edges against coupled reference | 16.70 | 16.55 |
| Learned feedback against coupled reference | 12.01 | 11.57 |
| Supply true incoming spikes, diagnostic only | 9.48 | 9.54 |
| Feedback minus ignore edges | −4.69 [−6.26, −3.19] | −4.99 [−5.94, −4.05] |
| Feedback penalty relative to independent task | +2.79 [1.40, 4.17] | +2.23 [1.33, 3.11] |

The GRU beat ignoring edges in 38/48 pairs and 46/48 four-cell schedules. The TCN pair contrast was −3.08 mV [−4.24, −2.01]. The diagnostic replay uses true presynaptic events that are unavailable in deployment. Its lower error suggests that inaccurate incoming events explain much of the extra error. With only two small circuit sizes, we cannot establish a network scaling law. The mean error did not grow monotonically.

![Learning curve and composition errors](cells-v1/cells.png)

The initial implementation incorrectly routed learned recurrent events into input channels. Those results are explicitly rejected. The corrected evaluator reconstructs both input channels from the entire predicted spike sequence and verifies the original current is unchanged. Replaying all 96 reference circuits using recorded incoming event lists without the online coupling code reproduced the voltages exactly. [Incident record](cells-v1/incident.md) · [Paired results](cells-v1/circuit_paired.csv) · [Per-seed comparisons](cells-v1/composition.csv)

## Scaling, cost and resolution

The pyramidal FNO at seed 11 scored 23.97, 22.88, 21.18 and 19.03 mV at 64, 128, 256 and 512 training examples. A learning curve with a fixed epoch count also changes the number of updates. Stimulus exclusion changes both sample count and diversity. Width, family, duration and costs are in [the trial table](cells-v1/scaling.csv).

Single-example inference includes input construction. The warm comparator is this study's Python-driven NEURON wrapper with one cell and a fixed-step loop. On 24 measured trials after warm-up, GRU inference averaged 1.68 ms for E and 1.74 ms for I, versus 19.53 and 9.75 ms in the reference implementation. Estimated break-even including training data and fitting was roughly 1,177 and 2,020 queries respectively. This divides each trial's fit time plus 512 times the solver cost by its per-query time saving, then averages across seeds. It omits search, validation data generation, deployment overhead and failed runs. The solver measurements predated some of the model timings and CPU load varied. No composition speedup is claimed. [Cost table](cells-v1/cost_mean.csv)

The frozen seed-11 E GRU scored 11.60, 11.73 and 11.72 mV on 48 matched references at 20, 40 and 80 integration steps/ms. At 80 steps/ms a simulation at 40 steps/ms scored 1.51 mV and first-order Richardson extrapolation from 20 and 40 scored 2.38 mV. The predicted trace is identical across these reference grids. This measures sensitivity to reference discretization, not learned arbitrary-resolution queries. See [the cell comparison](cells-v1/resolutions.csv) and [paired cortical transfer analysis](paired.csv) for different tasks.

## Mechanisms, posterior recovery and uncertainty

Finite contrasts used matched ±0.04 perturbations at 32 new schedules. The derivative-informed FNO adds half the mean squared error of one randomly chosen two-sided voltage difference per training cell to its voltage objective. On pyramidal cells, relative potassium response error fell from 1.255 to 1.191 and AMPA error from .999 to .998 at seed 11. A zero response predictor scores 1. Sensitivity preservation remains poor. The single-seed changes cannot establish improvement. [Sensitivities](cells-v1/sensitivity.csv)

The inverse pilot uses a uniform 5 × 5 grid on the two synaptic gains, known intrinsic gains and independent 2 mV Gaussian observation noise. Posterior weights are proportional to exp(−SSE/8). At 16 evenly spaced observations over 12 schedules, pyramidal GRU posterior-mean MAE for AMPA and GABA-A was .057 and .128. NEURON achieved .030 and .068. The prior center achieved .077 and .082. Recovering inhibition with the GRU was worse than guessing the center. This is a grid approximation on a small continuous-truth pilot. [All measurement windows](cells-v1/recovery.csv)

For simultaneous 90% split conformal intervals, calibrate the maximum pointwise absolute residual of the ensemble on 96 cases. On the original test the GRU covered 82.0% of E and 94.5% of I traces with mean widths of 150 and 152 mV. Under shifted intrinsic conductances, coverage was 84.4% and 81.3%. Rejecting the highest-risk 20% by peak ensemble disagreement reduced ordinary E RMSE from 11.40 to 10.40 mV. The very broad bands and coverage variation limit deployment. [Reliability](cells-v1/calibration.csv)

## Interpretation

Preserving feedback improved predictions compared with ignoring the circuit, yet a small voltage error near threshold could still erase or shift a spike. The clearest next test is a separately registered threshold-enriched training cohort compared against equal-sized random acquisition, with a fresh paired circuit holdout. These results do not establish cross-morphology generalization or parameter identifiability in recorded human neurons.
