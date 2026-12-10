# NeuroOperator | From cortical events to mechanistic inference

A guide to five experimental phases • Independent computational study • Results snapshot efa3cb9

## The answer in one experiment

Imagine two trials with the same circuit, the same stimulus and exactly the same list of input times. In the second trial, swap which cells receive those inputs within each population. The pooled input looks identical. HNN-Core produces different dipoles. A model that sees only pooled events has to make the same prediction twice. A graph can tell the inputs apart, yet in Phase III it reproduced just 6.3% of the size of the change. A coarse physical simulation plus a correction captured about 90%.

That experiment separates **having the information**, **using it to evolve the circuit** and **recovering the mechanism from the output**. Each turned out to be a separate challenge. By Phase V a purpose-built numerical solver reproduced the target waveform extremely closely. Inhibitory strength was still difficult to infer from sparse recordings.

![Phase III recipient reassignment experiment](phase3/figures/recipients.png)

## What is being modeled?

HNN-Core simulates a cortical column. The reduced Jones circuit used here contains 24 cells on a 3 by 3 mesh, including superficial and deep pyramidal cells and inhibitory basket cells. A stimulus generates external input events with timing jitter. Each event arrives at a particular recipient. Synaptic conductances rise and decay, membrane voltage evolves, and action potentials can influence other cells after a delay. Electrical currents along the extended dendrites of the pyramidal cells contribute to a current dipole. Aligned contributions add, and opposing contributions can cancel.

The outputs are layer 2/3 and layer 5 dipole traces in nA m and their sum. These are synthetic sources relevant to EEG and MEG modeling. The experiment does not predict a patient's scalp signal. There are no human recordings or clinical validation here.

Two unknown multipliers control the circuit. **a** scales proximal AMPA excitation. **b** scales GABA-A transmission from layer 5 basket cells to layer 5 pyramidal cells. A gain of 1 means the default strength. The main Phase V range was 0.6–1.4. The proximal and distal drive centers varied over 22–30 and 47–57 ms. Event jitter makes actual arrivals different even at the same centers.

The target solver uses 40 time steps per millisecond, or 0.025 ms per step. Its 80 ms simulation has 3,200 integration steps. The headline metric uses 80 output samples from 0 through 79 ms, one per millisecond. The separate 3,200 **training updates** in the replication are optimizer steps. Their number happens to match.

## How to read the numbers

For each schedule, sum the two layers. Compute the Euclidean length of the prediction error and divide by the Euclidean length of the true trace. Average those ratios across schedules. Zero means perfect agreement. A value of 0.00449 is a mean relative waveform error of about 0.449%. It is not a classification accuracy, an error bound for every case, or proof that the underlying cell states match. Small denominators and rare timing changes can make means and medians very different.

A neural operator learns a map from an input function to an output function. The FNO mixes time points by learning transformations of Fourier coefficients alongside local operations. DeepONet uses one network to encode the input and another to encode the query coordinate. A convolution learns local patterns. A graph model exchanges information along directed edges. A recurrent network carries a learned state between times. These biases matter because a sharp change at one cell can alter the timing of many later events. Each architecture still needs adequate observations and training examples.

The inverse question reverses the task. Given a noisy subset of dipole values and the stimulus, which values of a and b could explain them? Even a perfect forward solver can map many different gain pairs to observations that look equivalent at the available noise level.

## Phase I — How predictable is a trial from its schedule?

The first study ran 1,444 integrations and trained 36 networks. It compared ridge, PCA regression, MLP, CNN, DeepONet and FNO. On 48 held-out cases the mean-curve baseline scored 0.939, ridge 0.883, PCA ridge 0.889, MLP 0.868, CNN 0.904, DeepONet 0.862 and FNO 0.855. The 0.25 target was missed. With fixed event randomness the FNO scored 0.452 and MLP 0.627. Averaging eight trials reduced FNO error to 0.571. A conformal band covered 45/48 full trajectories, but was too wide to settle the inverse question.

For squared error the expected loss is the hidden conditional variance plus the squared distance of the predictor from the conditional mean. The cross term vanishes because deviations from that mean average to zero conditional on the input. Eight repeats per condition gave a variance estimate of 72.6% of mean squared signal. This is an energy fraction. Taking its square root does not give a strict bound on the mean of individual relative errors used in the leaderboard.

An audit caught overlapping random streams within early splits and a scale-dependent model selection issue. The corrected design spaced case seeds by 4,096 and used a common validation criterion. The original run remains in initial/. The Phase I report describes the corrected exploratory analysis.

![Phase I waveform comparisons](figures/traces.png)

## Phase II — Give the model the realized external inputs

The team of models was expanded by 47 networks and 2,198 integrations. Pre-integration external events were reconstructed from the drive generator. No future recurrent spikes or fine membrane traces were given to the direct predictor. On new cases, a fixed-randomness FNO scored 0.424. With fresh events the nominal FNO scored 0.864, event FNO 0.730 and local plus spectral hybrid 0.668. Peak latency error fell from 21.89 to 12.45 ms for the matched FNO comparison. The hybrid had slightly worse latency at 12.97 ms despite better waveform accuracy.

Reassignment within populations yielded a hidden energy estimate of 31.9%. Restricting exchanges to equal radial distance reduced it to 12.7%. The estimate uses half the expected squared difference between matched draws, normalized by signal energy. The interventions differ across experiments, so these percentages cannot be subtracted to identify independent causal variance components. More spatial information did not give a comparable fitted improvement.

Across 64 independent schedules the event FNO reduced gain MAE from 0.208 to 0.177. The paired change was −0.031 with 95% interval [−0.049, −0.014]. Most of the gain was excitatory. New HNN replays reduced reconstruction error from 0.764 to 0.631. Some models nevertheless made superficial output depend on a deep gain that had no such pathway in this configuration.

![Phase II information experiments](phase2/figures/information.png)

## Phase III — Can a graph learn who received what?

The connectivity table expanded grouped connections into 1,521 directed contacts, including 102 external contacts. It encoded recipients, receptors, spatial weighting and delays. With 1,024 training cases the earlier hybrid scored 0.678, pooled model 0.769, recipient encoder 0.768, delayed graph 0.795, shuffled graph 0.792 and graph with a change loss 0.804. The near tie with shuffled connectivity weakened the case that message passing had learned the circuit.

The decisive change was to run HNN at 0.05 ms and learn the discrepancy from 0.025 ms. The coarse trace scored 0.385, linear filter 0.310, direct neural mapping 0.285 and constrained residual 0.274. The residual model added a correction to the simulated layers. Its upper head excluded the deep gain where the circuit justified that restriction. This is specific to the tested connections. Inverse gain MAE was 0.194 for the prior center, 0.163 for the event hybrid and 0.175 for the graph.

## Phase IV — Which state matters?

A persistent trace and a second graph traversal moved diagnostic error from 0.847 to 0.808 but left the predicted change near 5.5% of the true RMS. In a separate physical ablation cohort the coarse solver scored 0.309. Removing recurrence raised error to 0.973, doubling capacitance to 1.363, replacing slow receptor kinetics with fast ones to 0.809 and removing spatial weight attenuation to 1.104. Removing distance-dependent delay scaling alone yielded 0.318. These interventions change the circuit and interact. They show dependence on the joint dynamics, without assigning independent percentages of the improvement.

On 32 independent cases the coarse solver scored 0.331, linear correction 0.260, constrained Fourier correction 0.214, reset-state model 0.222 and recurrent correction 0.212. The recurrent minus Fourier paired interval included zero. Fourier peak latency error was 3.31 ms versus 4.22 ms for recurrence. A faster Fourier arm scored 0.261 at 2.14× speed. The next question was whether changing the numerical approximation would do more than adding network capacity.

![Phase IV state and cost controls](phase4/state.png)

## Phase V — Correct the integration before learning the residual

The primary queue produced 38,624 checked HNN records, including repeated resolutions and interventions. There were 8,192 scrambled Sobol and 2,048 random training schedules. Discovery and confirmation used separate groups of 128 schedules. Calibration used 192 cases. Independent testing used 256 ordinary schedules and 96 apiece with shifted timing, extrapolated gains and a second pulse. Resolution and transfer queues added 2,048 and 320 integrations. The replay experiment alone ran another 512 HNN simulations. These counts refer to different work units. The 173 training checkpoints in the trial ledger include screening and early stops.

**Why changing the solver helped.** A larger numerical step changes when an input becomes effective, how gates evolve and when a threshold is crossed. A small timing shift can change a later recurrent event and a whole chain of responses. Multiplying the output amplitude or shifting an entire waveform cannot generally reverse this. The time-step experiments changed event delivery, voltage integration and gate updates together. They do not isolate one universal cause.

The specialized C++ implementation exports the fixed circuit, combines equivalent branches, removes redundant junctions and solves the branched cable equations. Its adaptive path exploits a minimum recurrent delay to advance cells within 1 ms windows. The algorithm can use shorter steps near rapid voltage changes and longer steps in quiet periods. It approximates channel updates using precomputed voltage-dependent functions. The original model and reference grid determine these choices. A different morphology, delay structure or set of ion channels requires fresh validation.

For a step spanning K reference ticks, the uncalibrated implicit weight is 0.5 + 0.5/K. The D20 arm uses K = 2 and accounts for the part of the step after an event arrives. The F arms fit small layer-specific adjustments on training simulations. The p arms use screened adaptive policies. The reference arm uses optimized integration on the original time grid. All of these use physical state computed at inference time.

The neural residual models share temporal encoders across recipient cells. Coarse cell dipoles, voltage and receptor features supply state, and local temporal convolutions and spectral mixing estimate corrections. The layer predictions sum cell contributions. Fine simulation supervision is used during fitting. Runtime includes generating the external events, computing the physical input and applying the deployed correction. This is an offline waveform task, not a validated streaming forecast.

**Why stop expanding data?** A patch model scored 0.18715, 0.17576, 0.17289, 0.17227 and 0.17189 at 256, 1,024, 2,048, 4,096 and 8,192 examples. The last doubling gained 0.00038. At 512 examples disagreement sampling scored 0.02787 and predicted-error sampling 0.02772 versus random 0.02651 and Sobol 0.02653. These small studies support redirecting compute, not a universal sample limit. The transport extension passed its pilot criterion but scored 0.02495 versus 0.02489 for D20net on the final cohort.

## Which improvements survived independent testing?

The first 128-case confirmation scored p54net at 0.00551. Its final score was 0.00895. Phase IV's historical 0.212 became 0.25798 on these new schedules. Only within-cohort comparisons use the same cases. The primary protocol used 10,000 paired schedule resamples and 98.75% individual intervals for four planned tests. The following differences are candidate minus control.

| Comparison | Mean change | Family-adjusted interval |
|---|---:|---:|
| D20 versus ordinary 20-step HNN | −0.31572 | [−0.32971, −0.30165] |
| D20net versus D20 | −0.02557 | [−0.02764, −0.02341] |
| mid8net versus mid8 | −0.00364 | [−0.00532, −0.00219] |
| mid8net versus Phase IV | −0.24033 | [−0.25387, −0.22712] |

The smallest hybrid mean was **tight8net at 0.004489** with a descriptive 95% interval [0.002294, 0.007398]. Its solver alone scored 0.004674. The correction reduced the mean by 0.000185 but won on only 30.5% of cases. The median got worse, from 0.000271 to 0.000334. The worst corrected case was 0.217. Reporting only the mean hides that trade-off. This winning arm was selected descriptively among many reported arms.

The same hybrid scored 0.00676 with unseen timing, 0.01005 under gain extrapolation and 0.00435 with double pulses. Upper and deep errors were 0.000792 and 0.004478 on the ordinary test. Absolute peak times matched at the 1 ms sampling grid and relative centered power error was 0.00107. Exact sampled peak agreement cannot establish submillisecond spike accuracy. An 80 ms spectrum also has only 12.5 Hz bin spacing.

## Cost and the meaning of fidelity

![Orange marks net-suffix neural corrections. Teal highlights selected numerical solvers. Gray marks other comparisons. Timing uses 24 schedules.](NeuroOperator-cost.png)

Warm single-schedule CPU timing used 24 schedules. Stock HNN took 499.9 ms. D20net took 33.9 ms, mid8net 49.0 ms, tight8net 53.7 ms, numerical p34 50.9 ms and the optimized grid reference 55.1 ms. The latter scored about 5.16 × 10⁻⁸. For high accuracy p34 was both faster and more accurate than tight8net. Against the optimized reference, tight8net speed was 1.028× with 95% interval [0.978, 1.078]. Most acceleration came from specializing the simulation. The comparisons include warm inference costs and exclude development, training and cold initialization.

The primary HNN ledger totals about 6.41 summed worker-hours and the recorded trials about 2.66 summed training hours. These quantities overlap in wall time and omit additional studies. For a chosen deployment the break-even query count is its attributable offline cost divided by the per-query saving, rounded up, provided the saving is positive. The full research campaign should not be attributed to a single deployed arm.

**What is the reference?** On 128 development cases HNN at 40 steps/ms differed from 80 steps/ms by 0.220 and from 160 steps/ms by 0.303 using the finer result as denominator. A model can faithfully reproduce numerical choices of a fixed solver. That does not establish convergence to continuous dynamics, accuracy in another cortical network, or agreement with a living brain.

## Mechanisms, uncertainty and experiments

**Perturbations.** Finite contrasts change a gain in both directions with events fixed. On 64 paired cases mid8net had relative response-change errors of 0.077 for recipient swaps, 0.053 for NMDA changes, 0.064 for GABA-B changes, 0.052 for excitation and 0.091 for inhibition at the main gain step 0.04. At step 0.0025 inhibitory contrast error rose to 0.651 on 32 cases. Errors that are tiny compared with the whole trace can be large compared with the effect being measured. Finite differences across spike thresholds need not behave like smooth derivatives.

**Inverse inference.** The evaluation used 64 independent event schedules, an 8 by 8 gain grid and Gaussian likelihoods on 14 aggregate observations with repeated noise draws. At noise standard deviation 0.001, continuous-truth gain MAE was 0.2074 for the prior center, 0.11894 for Phase IV, 0.11252 for D20net, 0.11262 for mid8net and 0.11250 for the optimized reference. D20net minus Phase IV was −0.00643 with paired 95% interval [−0.01355, 0.00053]. The forward gain did not establish a reliable parameter improvement. D20net errors were 0.0438 for excitation and 0.1812 for inhibition. The reference had almost the same imbalance. Partial observation, grid resolution, noise and limited sensitivity remain plausible limitations. This is practical ambiguity, not a proof of structural non-identifiability.

**Independent checks.** Eight estimators each contributed 64 posterior-mean HNN replays for the first noise draw. Mean waveform errors were 0.7973 for the prior center, 0.2011 for Phase IV, 0.1740 for D20net and 0.1768 for the optimized reference. A close replay does not uniquely identify the original gains. Separately, a fresh 3,200-update p54 model reproduced the checkpoint weights and training history exactly. This tested one training run, not every model.

**Uncertainty.** A simultaneous band must contain every sampled time point. On the final set, nominal 90% constant and ensemble-scaled bands for mid8net covered 88.7% and 85.9%, respectively. The latter reduced mean width from 0.000602 to 0.000254 nA m. Fvarnet's ensemble band reached 91.0% with width 0.000186. Coverage applies to the specified cohort. Exchangeability under distribution shift is not guaranteed. For D20net the nominal 90% continuous-truth gain intervals with within-bin interpolation covered 85.1% for excitation and 69.7% for inhibition. These posterior intervals are distinct from the waveform bands.

**Experiment selection.** D20net passed the prespecified forward, assignment and gain sensitivity checks. A training-only design chose observation times using local sensitivity and log determinant information. At noise 0.001 its aggregate design improved gain MAE over the average random design by 0.0100. Its change versus uniform sampling was −0.00670 [−0.01659, 0.00254]. A benefit over a regular sampling schedule remains unresolved. The experiment selected measurement times, not arbitrary new stimulation protocols.

## What to use and what to investigate next

For reproducing the pinned simulator, start with the optimized grid reference. Use p34 when accepting a small numerical discrepancy buys enough time. D20net offers a faster hybrid when larger errors are tolerable. For mechanistic studies, inspect contrasts and posterior coverage at the relevant perturbation size, then replay representative candidates through HNN. The next high-value experiment would compare stimulation protocols targeting inhibitory sensitivity with an equal observation budget and a finer inference grid. Larger circuits and real recordings require separate validation.

## Links and provenance

The work connects operator learning, biophysical neuron modeling and cortical dipole simulation. These are intellectual connections. This project is an independent study with no claim of endorsement or priority.

- [Satvik Saluja on GitHub](https://github.com/SatvikSaluja) • [GSoC HNN work](https://github.com/SatvikSaluja/GSoC-HNN-2026) • [HNN fork](https://github.com/SatvikSaluja/hnn-core)
- [NeuroTwinBench](https://github.com/SatvikSaluja/NeuroTwinBench) motivates testing mechanism recovery separately from prediction. [StreamGLM](https://github.com/SatvikSaluja/StreamGLM) motivates structured baselines and computational accounting.
- [hdCompass](https://github.com/SatvikSaluja/hdCompass) motivates trajectory comparisons. [CellShift](https://github.com/SatvikSaluja/CellShift) motivates independent shift and calibration tests. [NeMoS fork](https://github.com/SatvikSaluja/nemos) provides statistical modeling context.
- [HNN-Core](https://github.com/jonescompneurolab/hnn-core) • [NEURON](https://github.com/neuronsimulator/nrn) • [NeuralOperator](https://github.com/neuraloperator/neuraloperator) • [Jaxley](https://github.com/jaxleyverse/jaxley)
- [Fourier Neural Operator](https://arxiv.org/abs/2010.08895) and [Neural Operator](https://arxiv.org/abs/2108.08481) provide the function-learning foundations. [Localized kernels](https://arxiv.org/abs/2402.16845) motivate combining global spectral structure with local detail.
- [NOBLE paper](https://arxiv.org/abs/2611.06933) and [implementation](https://github.com/neuraloperator/noble) connect Anandkumar and Anastassiou's single-neuron voltage and spike timing work to the question of population-level temporal fidelity. Here the endpoint is a sum of layer dipoles, with direct tests of recipient reassignment.
- [Tolley and colleagues on biophysical simulation-based inference](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011108) connects Jones's cortical modeling to practical identifiability. Here a low-dimensional likelihood grid made posterior behavior and replay directly inspectable.
- [Conformal operator prediction](https://arxiv.org/abs/2402.01960) informs the distinction between coverage and useful width. [Solver-in-the-loop](https://arxiv.org/abs/2007.00016) provides context for combining numerical dynamics and learned corrections.

The source checkout has no configured Git remote. No public NeuroOperator URL was verified. The local Git bundle preserves versioned history. The results archive includes the original phase reports and tables. Large raw simulation caches, external environments and untracked model files are separate from Git history.

## Appendix | All Phase V forward methods

Mean relative error on the 256 independent cases and three shifts of 96 cases each. The last column is warm single-schedule time in milliseconds. The reference row is the optimized numerical approximation to stock HNN. The table is alphabetical to retain all controls.

| Method | IID | Timing | Gains | Double | ms |
|---|---:|---:|---:|---:|---:|
| C16 | 0.503 | 0.4673 | 0.5213 | 0.526 | 233.77 |
| C20 | 0.3662 | 0.3534 | 0.3729 | 0.3874 | 281.23 |
| C20cell | 0.1124 | 0.1941 | 0.125 | 0.125 | 290.48 |
| C20long | 0.1077 | 0.1972 | 0.1189 | 0.1289 | 286.94 |
| C25 | 0.2438 | 0.2518 | 0.2636 | 0.2551 | 333.72 |
| C30 | 0.1473 | 0.1727 | 0.1639 | 0.1644 | 389.78 |
| C32 | 0.1188 | 0.1276 | 0.125 | 0.1327 | 412.66 |
| D20 | 0.05046 | 0.05213 | 0.05859 | 0.05143 | 27.55 |
| D20linear | 0.03609 | 0.04369 | 0.04471 | 0.03599 | 54.40 |
| D20net | 0.02489 | 0.03455 | 0.03475 | 0.02786 | 33.86 |
| D20one | 0.02815 | 0.03823 | 0.03769 | 0.02944 | 32.93 |
| D20patch | 0.03195 | 0.04489 | 0.0415 | 0.03223 | 55.93 |
| D20shift | 0.02495 | 0.03405 | 0.03457 | 0.02779 | 33.97 |
| D20shiftShort | 0.02688 | 0.03613 | 0.03698 | 0.02881 | 33.30 |
| D20small | 0.02719 | 0.03775 | 0.0371 | 0.02907 | 32.49 |
| F10 | 0.04316 | 0.08938 | 0.05114 | 0.04299 | 16.15 |
| F10linear | 0.0416 | 0.08649 | 0.0485 | 0.04224 | 16.25 |
| F10net | 0.03016 | 0.07798 | 0.03663 | 0.03309 | 22.16 |
| F20 | 0.01188 | 0.02049 | 0.02225 | 0.01406 | 29.00 |
| F20linear | 0.01137 | 0.02034 | 0.02161 | 0.01368 | 29.11 |
| F20net | 0.01063 | 0.01999 | 0.02105 | 0.01342 | 35.51 |
| Fvar | 0.007089 | 0.01183 | 0.01514 | 0.007158 | 41.13 |
| Fvarlinear | 0.007502 | 0.012 | 0.01547 | 0.00764 | 41.21 |
| Fvarnet | 0.006908 | 0.01182 | 0.01514 | 0.007067 | 47.34 |
| P2event | 0.7271 | 0.8259 | 0.7351 | 0.9611 | 2.59 |
| P2hybrid | 0.6809 | 0.7918 | 0.6861 | 0.9564 | 2.69 |
| P2nom | 0.8519 | 0.9044 | 0.8708 | 0.9297 | 1.98 |
| P3 | 0.2582 | 0.3262 | 0.2627 | 0.269 | 282.92 |
| P4 | 0.258 | 0.3163 | 0.2635 | 0.2776 | 289.40 |
| P4fast | 0.3032 | 0.4164 | 0.3154 | 0.3074 | 236.27 |
| gainloss | 0.02743 | 0.03874 | 0.0374 | 0.02908 | 32.46 |
| grid | 0.2667 | 0.3169 | 0.2727 | 0.2701 | 282.14 |
| linear | 0.295 | 0.3201 | 0.2978 | 0.3059 | 281.50 |
| loose4 | 0.04849 | 0.07821 | 0.06524 | 0.04304 | 37.11 |
| loose4linear | 0.04461 | 0.0756 | 0.06313 | 0.04189 | 37.32 |
| loose4net | 0.03233 | 0.06524 | 0.05223 | 0.03696 | 43.59 |
| mid8 | 0.02129 | 0.04083 | 0.03693 | 0.01757 | 42.04 |
| mid8linear | 0.02238 | 0.04109 | 0.03833 | 0.01968 | 42.14 |
| mid8net | 0.01765 | 0.03863 | 0.03444 | 0.01789 | 48.97 |
| p34 | 0.0002419 | 0.00036 | 0.0003282 | 0.001246 | 50.87 |
| p54 | 0.00974 | 0.02248 | 0.01573 | 0.00816 | 45.74 |
| p54linear | 0.01035 | 0.02273 | 0.01631 | 0.009232 | 45.85 |
| p54net | 0.008947 | 0.0222 | 0.01501 | 0.007631 | 52.82 |
| p57 | 0.0365 | 0.05916 | 0.05635 | 0.03353 | 32.68 |
| p57linear | 0.03268 | 0.05815 | 0.05312 | 0.03037 | 32.81 |
| p57net | 0.02473 | 0.05099 | 0.04666 | 0.02733 | 39.02 |
| paired | 0.0271 | 0.03785 | 0.03702 | 0.02915 | 32.25 |
| patch | 0.1589 | 0.2875 | 0.1657 | 0.1631 | 282.32 |
| patch32 | 0.06888 | 0.1196 | 0.07768 | 0.08048 | 414.05 |
| rapid4 | 0.07634 | 0.105 | 0.09687 | 0.07499 | 30.04 |
| rapid4linear | 0.05818 | 0.09903 | 0.08156 | 0.05709 | 30.14 |
| rapid4net | 0.03912 | 0.07656 | 0.0651 | 0.04774 | 36.09 |
| reference | 5.16e-08 | 1.504e-07 | 4.433e-08 | 9.121e-08 | 55.14 |
| tight8 | 0.004674 | 0.006828 | 0.01023 | 0.004274 | 46.50 |
| tight8linear | 0.005042 | 0.007092 | 0.01058 | 0.004716 | 46.58 |
| tight8net | 0.004489 | 0.00676 | 0.01005 | 0.00435 | 53.65 |
