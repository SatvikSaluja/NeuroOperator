# What survives population averaging? State and recipient identity in cortical simulation

## Abstract

Changing which cortical cells receive the same external events changes the current dipole substantially. On 32 independent schedules, the Phase III graph captured 6.4% of the root-mean-square change. Coarse physical integration followed by a constrained Fourier correction captured 92.3%. A recurrent correction improved over resetting its hidden state at each sample, but gave no clear improvement over the Fourier correction in waveform accuracy, recipient effects or inhibitory sensitivity. The strongest evidence for the physical solver concerns the joint evolution of cell-specific responses before aggregation. We cannot attribute the advantage to any single physical state variable.

![Recipient effects and time–accuracy trade-off](state.png)

## Design and estimands

We retained the [Phase III circuit and protocol](../phase3/REPORT.md) at commit 9711d07. Commit a652874 froze the independent cohort and decision rule before fitting. We sampled 32 new combinations of two gains in [0.6, 1.4], proximal times in [22, 30] ms, distal times in [47, 57] ms and fresh external streams. Seven independent within-group permutations preserve pooled events exactly. Generalization here concerns unseen realizations within the same ranges, geometry and pulse family. The first 12 schedules also received physical interventions, common-event gain perturbations and inverse tests.

We compare upper and deep dipoles and their sum at 1 ms intervals over 80 ms. The primary endpoint is the mean of per-schedule aggregate relative Euclidean errors. Intervals for differences resample schedules with paired predictions intact (2,000 replicates, 4,000 for ratios). They condition on the trained ensembles. Secondary contrasts are exploratory. The prespecified superiority gate requires a negative upper confidence bound and preservation of change skill and sensitivity.

For each reassignment let D be the change in the detailed waveform. Change skill is 1 − Σ‖D − D̂‖²/Σ‖D‖². Zero corresponds to predicting no change. RMS ratio measures magnitude alone. The hidden fraction Σ‖D‖²/Σ(‖Y‖² + ‖Y′‖²) was **0.316 [0.260, 0.383]**, consistent with Phase II's 0.319 and Phase III's 0.308. Under independent exchangeable assignments conditional on the event lists this estimates a conditional variance fraction. It uses pooled second moments, unlike mean relative error. The result is specific to this intervention distribution.

## Where the graph loses the signal

The archived 800-update graph achieved relative error 0.755 and change skill 0.005 [−0.002, 0.012]. Instantaneous, shuffled and no-communication variants gave errors 0.760, 0.752 and 0.723. Even the no-communication encoder captured only 7.2% of change RMS. Transmission delays alone cannot explain the failure.

For two archived seeds we recorded paired changes in each cell's hidden representation. Let P replace each cell vector by its population mean, replicated over cells. The fraction ‖PΔH‖²/‖ΔH‖² measures the energy in the subspace available to the readout. It was 0.57% and 0.56% before communication, 1.07% and 0.80% after mixing, and **0.57% and 0.76% immediately before pooling**. Recipient differences persisted among cells. The single message step did not homogenize the states. Averaging cancels most differences, and the trained decoder failed to exploit what remained. This projection measures feature energy, not information in bits or an upper bound on prediction skill. A small component could still be informative.

A matched diagnostic used 26,669 parameters, 400 AdamW updates and seeds 11 and 29 per arm. Starting with the original graph, we changed external double-exponential rise/decay times from 0.3/2 and 0.3/12 ms to HNN's 0.5/5 and 1/20 ms. We then added a persistent trace m(t) = exp(−1/5)m(t−1) + [1−exp(−1/5)] message(t) before pooling. Finally we passed the signed, tanh-transformed trace through a second delayed graph traversal with shared weights. This tests a bounded interaction depth, without full recurrent feedback or voltage-dependent currents.

|Cumulative intervention|Error|Change RMS ratio|Change skill|
|---|---:|---:|---:|
|Original|0.847|0.055|−0.0017|
|Matched time constants|0.823|0.059|0.0006|
|Persistent trace|0.813|0.055|0.0012|
|Second traversal|0.808|0.055|0.0018|

The last arm improved waveform error by 0.039 [0.027, 0.053] but still missed the intervention. A post hoc sample check using 256 randomly selected examples repeated four times gave 0.851 versus 0.847 with 1,024 distinct examples. The same two seeds at the archived 800-update budget gave 0.763 and change skill 0.0034. The training errors at 800 updates remained 0.857 and 0.771. Optimization budget matters for waveforms, and there is little evidence here for a large train–test gap. Two seeds and different cosine schedules cannot establish convergence or a sample complexity law.

## Why the coarse solver helps

The pinned HNN source sets NEURON's time step and advances with ParallelContext.psolve. Doubling the step from 0.025 to 0.05 ms keeps 24 multicompartment cells, section capacitances, ionic mechanisms, evolving voltage and gating variables, receptor-specific Exp2Syn conductances, voltage-dependent driving forces, thresholded recurrent events, distance-weighted contacts and transmission delays. The graph receives only exogenous events and anatomy. The corrections receive the two coarse layer traces, including the effects of integration. No detailed internal state is an input. Discretization can change spike timing and subsequent events, so the reference is numerical rather than exact.

We changed one setting per simulation on the first 12 paired schedules. All effects are relative to the original fine circuit. Confidence intervals below are paired differences from the unmodified 0.05 ms solver.

|Intervention|Error|Difference [95% interval]|Change skill|
|---|---:|---:|---:|
|Coarse control|0.309|0|0.712|
|Step 0.0625 ms|0.446|+0.136 [0.117, 0.156]|0.437|
|Zero recurrent weights|0.973|+0.664 [0.423, 0.912]|−0.233|
|Double all membrane capacitances|1.363|+1.054 [0.956, 1.149]|−0.519|
|Use fast kinetics for NMDA and GABA-B|0.809|+0.500 [0.358, 0.659]|−0.046|
|Use slow kinetics for AMPA and GABA-A|1.042|+0.733 [0.629, 0.844]|−0.401|
|Remove spatial weight attenuation|1.104|+0.795 [0.611, 0.983]|−0.383|
|Remove distance scaling of delay|0.318|+0.008 [−0.028, 0.050]|0.555|

Changing capacitance perturbs membrane evolution and subsequently spiking. Flattening weights changes total conductance as well as spatial selectivity. The interventions differ in size and interact through the circuit. Their magnitudes cannot rank independent causal contributions. Constant base delays retained much of the waveform accuracy, while changing kinetics or removing recurrence destroyed change skill. The near-unit RMS ratio at 0.0625 ms despite skill of only 0.437 illustrates why direction matters.

## Does learned memory add value?

A 16-channel GRU updates a latent state from local encodings of coarse traces. A skip connection and convolutional head estimate the fine-minus-coarse residual. Resetting the GRU to zero each millisecond removes state carry while keeping the same registered parameters and local context. Recurrent weights then have no effective role. Both models have centered five-tap input and output convolutions and are offline. Neither updates NEURON during integration. A separate upper-only prediction prevents a false upper response to deep inhibition in this particular graph. We used the same 256 paired training cases, 40 validation cases, layer RMS scaling, three seeds, 500 AdamW updates per branch, batches of 32 and validation every 20 steps as Phase III. The 0.05 ms Fourier and linear estimates reuse frozen checkpoints and taps. At 0.0625 ms we refit Fourier and recurrent corrections on matched pairs.

|Method|Error|Reassigned error|Change skill|Power error|Peak latency error, ms|
|---|---:|---:|---:|---:|---:|
|Coarse 0.05|0.331|0.342|0.700|0.050|4.63|
|Linear|0.260|0.272|0.810|0.093|5.50|
|Phase III constrained Fourier|0.214|0.231|0.860|0.075|3.31|
|Reset|0.222|0.241|0.846|0.086|4.28|
|Recurrent|0.212|0.230|0.858|0.076|4.22|
|Coarse 0.0625|0.472|0.497|0.406|0.064|4.59|
|Faster Fourier|0.261|0.287|0.808|0.095|5.38|
|Faster recurrent|0.261|0.284|0.804|0.090|3.81|

Memory minus reset was −0.0095 [−0.0128, −0.0058] and memory minus linear −0.0475 [−0.0572, −0.0378]. **Memory minus Phase III was −0.0020 [−0.0056, +0.0014].** The change skill difference was −0.0011 [−0.0037, +0.0017]. Upper/deep errors were 0.166/0.214 versus 0.168/0.216. Power error measures relative error in summed non-DC spectral power. Both learned corrections worsened it versus raw coarse HNN. Fifteen recurrent and sixteen Fourier cases beat 0.20. On the earlier 64 schedules the ordering reversed at 0.276 versus 0.274, with paired interval [−0.0002, +0.0058]. These cohorts should not be compared as if training improved between phases.

## Mechanism and inverse validation

For proximal AMPA gain and deep basket-to-pyramidal GABA-A gain, respectively, relative errors of aggregate central differences at ±0.04 were 0.561/0.909 coarse, 0.515/0.859 linear, 0.469/0.856 Fourier and 0.471/0.865 recurrent. Inhibitory cosine fell from 0.595 Fourier to 0.586 recurrent. The difference in normalized squared inhibitory response error was +0.014 [−0.008, +0.037]. These finite perturbations do not assume smooth spike generation.

We used 14 aggregate measurements every 4 ms from 20 to 72 ms, 16 independent noise draws per schedule and Gaussian SD 0.001 nA m. We normalized likelihoods over the common uniform 4 × 4 gain grid from 0.7 to 1.3 and replayed each first-draw posterior mean in detailed HNN. Mean absolute gain errors were 0.1182 coarse, 0.1174 linear, 0.1181 Fourier and 0.1171 recurrent. Memory minus Fourier was −0.0011 [−0.0044, +0.0030]. Replay waveform errors were 0.247 versus 0.233, difference +0.014 [−0.010, +0.057]. The recurrent excitation/inhibition errors were 0.059/0.175. Nominal 90% marginal intervals covered only 9.9%/48.4%, versus Fourier's 8.3%/48.4%. The grid excludes some truths and the likelihood ignores approximation error. Noise replicates cannot correct these defects. No gain recovery or calibration improvement is established.

## Computational frontier and decision

Serial warm measurements on an Intel Core Ultra 7 155H used one numerical thread, rotating solver order across 12 cases after warm-up. We timed network creation, event generation, integration and trace extraction, then added median batch-one correction time including normalization. Model loading and disk access are excluded. Detailed HNN took 541 ms. Break-even estimates charge fine and coarse training and validation pairs at measured median rates plus fitting, divided by seconds saved per query. They exclude research overhead.

|Method|Total ms|Speed|Fit seconds|Cold break-even queries|
|---|---:|---:|---:|---:|
|Coarse 0.05|302|1.79×|0|0|
|Linear|302|1.79×|0.002|902|
|Phase III Fourier|303|1.79×|16.7|1,118|
|Reset|303|1.79×|15.6|1,114|
|Recurrent|308|1.75×|40.3|1,247|
|Coarse 0.0625|252|2.15×|0|0|
|Faster Fourier|253|2.14×|13.2|862|
|Faster recurrent|259|2.09×|49.1|1,007|

The faster Fourier correction costs about 50 ms less than Phase III but adds 0.047 [0.038, 0.056] error. Differences of fractions of a millisecond should not determine a frontier. The 1,028 saved simulations used 414 summed worker seconds and 34 new fits used 220 seconds. Maximum logged worker RSS was 278 MiB for simulation and 791 MiB for fitting. Validation repeats and earlier studies are excluded.

**Stop the architecture investigation.** The data support preserving cell-specific evolution through physical integration before learning an observable correction. Learned memory helped against its reset control but failed the superiority gate. No tested method met the joint accuracy, mechanistic and speed targets. Retain Phase III for approximate waveform studies and detailed HNN for mechanistic conclusions. This result applies to the tested reduced circuit. It leaves open whether other state representations can capture recurrent interactions.

## Research context

[Recurrent neural operators for history-dependent materials](https://arxiv.org/abs/2210.17443) learn latent internal variables, and [state-space operator benchmarks](https://arxiv.org/abs/2409.03231) examine sequence memory in dynamical systems. Our reset experiment tests a narrower hypothesis about a residual mapping. [Residual multi-fidelity DeepONet](https://link.springer.com/article/10.1186/s40323-023-00249-9) motivates learning discrepancies. [Solver-in-the-Loop](https://arxiv.org/abs/2007.00016) trains through iterative updates, whereas our coarse trajectory is fixed before correction.

[Anastassiou, Anandkumar and collaborators](https://arxiv.org/abs/2611.06933) model cellular voltage and spike timing. [Biophysical microcircuit surrogates](https://pubmed.ncbi.nlm.nih.gov/36341568/) already address accelerating neural simulation. [Jones's HNN framework](https://hnn.brown.edu/) motivates layer dipoles, and [Tolley and colleagues](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011108) motivate testing parameter recovery separately. Our contribution is the matched comparison of hidden recipient changes, feature projection, physical interventions and detailed replays. We claim no priority for recurrent or multi-fidelity architecture design.

## Reproduction

From the repository root use the [existing environment](../README.md) and run `bash phase4/run.sh` in a disposable checkout. It checks the frozen schedule digest and reuses complete records. For fresh Phase IV training and simulations move phase4/data, phase4/ck and phase4/*.pt aside in that checkout first. Retain all earlier artifacts. The full script rewrites tables and timings. For read-only scientific checks run `source phase3/env.sh` and `"$ML" phase4/verify.py`. This recomputes errors and intervention skill, checks event and replay identities, repeats the paired bootstrap independently and refits both recurrent branches for seed 11 in temporary storage. All 39 serial solver traces were identical to saved outputs.

The key tables are [paired contrasts](paired.csv), [physical interventions](physics.csv), [graph projections](diagnostic.csv), [sensitivities](sensitivity.csv), [inverse results](inverse.csv) and [costs](cost.csv). The initial timing pass overlapped replay generation and is retained separately in overlap files. The initial solver wrapper rejected a keyword before producing results and one early inference invocation preceded completion of the candidate bank. Both were corrected before analysis. The original cost log covers 32 fits before the two subset diagnostics. Checkpoints include all 34 fits.
