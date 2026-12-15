# Which external events must a cortical neural operator observe?

**NeuroOperator Phase II · Independent simulation study · December 2026**

## Abstract

We added 2,198 HNN-Core integrations and 47 trained networks to an existing study of evoked dipoles. Providing realized external event densities reduced mean aggregate relative L2 error from .864 to .730 at matched training size and architecture. A longer-trained local–spectral hybrid achieved .668. The primary benefit was identifying individual responses under event jitter. However, a second bottleneck emerged. Exchanging the recipient cells of the same event times within each population left pooled inputs unchanged while changing the dipole. The estimated hidden variance fraction was .319. Preserving distance groups reduced this estimate to .127, yet in a fresh cohort the fitted networks made little use of that information. Gain recovery improved across randomized schedules but worsened in a fixed-schedule comparison. These results support event conditioning and constrain claims about biological fidelity, inversion and experiment selection.

## Introduction

A cortical simulator generates a particular trial. A model given only a nominal schedule can average over the unobserved trial. This creates two separate questions. How much response variation is predictable from the supplied information? How effectively does a fitted model exploit that information?

The [Phase I study](../docs/REPORT.md) used two gains in a 24-cell Jones circuit. We retained the simulator, parameters, split membership and all prior artifacts. The new intervention asks which details of exogenous events determine the aggregate waveform. The second question, motivated by NeuroTwinBench, is whether accurate response prediction preserves evidence about the circuit.

## Related work and boundaries

[Anandkumar and collaborators' operator work](https://arxiv.org/pdf/2108.08481) motivates testing the same weights at multiple query resolutions. [Ghafourpour et al.](https://arxiv.org/pdf/2611.06933), including Duruisseaux, Anastassiou and Anandkumar, model voltage across inhibitory cells with informative conditioning and spike-aware training. We use upcoming input events available before simulation. An arbitrary threshold on a signed cortical dipole has no corresponding spike interpretation. [Tolley, Rodrigues, Gramfort and Jones](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011108) examine local HNN recovery with SBI. Our finite posterior permits a controlled replacement of the likelihood bank. The [literature audit](REVIEW.md) details the primary sources, implementation checks and limits. We claim no priority.

## Methods and experimental setup

Three tasks share gains, nominal proximal and distal schedules, and layer targets. **A** holds the event seed fixed, **B** supplies realized event densities by drive and recipient population, and **C** withholds events and estimates the conditional mean or distribution. **H** denotes an exploratory hybrid for task B. We checked regenerated timestamps against HNN before solving. No membrane states or recurrent spike times enter an input. The prior corrected archive passed all checksums. Nine Phase I simulations and a full Phase I FNO fit replayed exactly. A new 1,024-case FNO fit also reproduced all checkpoint weights and validation history.

For a representation $R$, mean squared error separates into $E\,\mathrm{tr}\,\mathrm{Cov}(Y|R)$ and $E\|E[Y|R]-f(R)\|^2$. We divide both by the same aggregate second moment. We also report the distinct case-averaged relative L2. Three neural seeds were used for the main comparisons. Training settings and validation-based ablations are listed in [the methods](METHODS.md). The independent test includes 64 settings per regime, plus 32 cases per shift. A later spatial analysis has a separate 64-case evaluation. Intervals resample settings, not individual time points or noise draws.

## Results

### 1. The missing information is measurable

Phase I reproduced .8546 randomized and .4522 common-seed relative error. Eight repeats at 48 settings gave normalized variance .7259, pooled RMS floor .8520 and pooled model MSE .7438. Estimated excess was .0180 [.0039, .0327], conditional on the pooled denominator. The new repeated cohort of 32 settings gave .7280 variance and .0253 excess for C. Merely fitting a larger nominal model has little room to reduce this particular squared risk.

At 24 settings a two-by-two factorial exchange of independent event streams attributed 64.8% of conditional variance to proximal times, 9.1% to distal times and 26.2% to interaction. Recurrent transmission and topology were deterministic in this design. The timing draw is the exogenous spike sequence. Counting those as separate noise sources would duplicate variance.

A second intervention randomly reassigned the same events within each target population. An ideal model observing unordered event times within each group cannot distinguish the resulting pair. Their mean relative waveform distance was .834. Half the paired squared difference estimated a hidden fraction of .319 [.272, .371] of aggregate second moment. Preserving squared distance from the drive origin within each population reduced the estimate to .127 [.104, .154]. Rounding event times to 1 ms changed the waveform by .481 on average. This last intervention measures perturbation sensitivity and does not estimate an irreducible floor.

![A case near the median reassignment distance and estimated conditional variance fractions. The schedule estimate uses the Phase I repeat cohort. Intervals on the assignment estimates resample 64 cases.](figures/information.png)

### 2. Forward prediction improved, with limits

|Predictor|Phase I ID cases|New ID cases (95% interval)|Peak latency MAE, ms|Power error|
|---|---:|---:|---:|---:|
|Original fixed FNO|.452|.480 [.438,.522]|14.77|.251|
|A, fixed FNO|.403|.424 [.384,.465]|13.14|.212|
|Original randomized FNO|.855|.875 [.845,.907]|17.44|.703|
|C, nominal FNO|.850|.864 [.832,.898]|21.89|.702|
|B, event FNO|.726|.730 [.690,.767]|12.45|.544|
|H, event hybrid|.672|.668 [.632,.703]|12.97|.473|

On new settings, B minus C was −.135 [−.161, −.107]. Peak timing improved by 9.44 ms [3.69, 15.10]. Moving the jitter offsets to other settings while retaining nominal times raised B error to .979. Group-specific shuffles hurt most for proximal L5 pyramidal events (+.134) and L5 basket events (+.071). These effects describe model dependence, not causal variance shares.

H improved waveform error relative to B by .061 [.043, .079] but its latency difference of +.52 ms [−1.91, 2.98] was inconclusive. About one-third of H predictions switched the largest deflection between the two sides of 45 ms. Its derivative error was .860, weighted cross-layer phase error .781 radians and layer-plane trajectory length error .453. A had .149 superficial and .438 deep relative error. H had .525 and .681. Two channels support this geometric comparison but cannot establish preservation of a neuronal population manifold.

An exploratory longer residual Fourier fit reached .399 on the new fixed cohort. Only 5 of 64 of those traces scored below .20. Neither B nor H reached .20 for any new ID case. The study did not achieve a mean of .20 in the event-conditioned task or .10 in the controlled task.

![Transfer across schedules and sampling grids. Fine shows weights used directly before the dilation diagnostic.](figures/forward.png)

### 3. What helped and what failed

* At 256 cases, validation error of the local model was .906 nominal, .899 pooled by drive, .826 binned by target population, .810 smoothed by population and .840 with a separate channel per cell. A linear impulse-response ridge baseline achieved .833 on new event trials. An aligned two-frame kernel estimator reached .587 on fixed trials.
* At 256, 512 and 1,024 cases the compact event FNO scored .770, .736 and .714 on validation at seed 11. The last configuration averaged .713 across three individual fits. At 512, retrospective maximin gave .735 versus .736 for the Sobol prefix. These data do not justify preferring active acquisition. A direct jump to 10,000 trajectories would leave the population pooling ambiguity intact.
* At 256, derivative, multiscale and spectral penalties gave .771, .769 and .788 against .770 MSE. Spectral training reduced power error from .473 to .440 but increased latency error from 15.2 to 16.9 ms. Equal physical scaling gave .762, and a .5 ms training grid gave .770 when rescored at 1 ms. No loss resolved the problem. H selected steps 800, 760 and 560 from 2,400 updates. Extra training did not sustain validation improvements.
* B scored .792 on later drives and .649 on higher gain. Double stimulation reversed the advantage, .994 versus .902 for C, difference +.092 [.026, .159]. Single-pulse training does not cover the new temporal interactions. A smaller relative error at high gain need not mean smaller absolute error.
* B transferred to .5 ms with error .731. H went from .668 to .893. Doubling convolution dilation and padding to preserve milliseconds restored .672. Interpolating the coarse prediction gave .673, with a paired difference interval [−.0042, .0008]. This post hoc diagnostic implicates filter support and provides no convincing advantage over interpolation.

### 4. Information retained versus information learned

In the new spatial replication we matched the hybrid architecture and 800-update budget. The primary contrast was grouping by distance within population versus population alone. The new cohort had no role in choosing representations.

|Event representation|Aggregate error|L2/3 error|L5 error|Gain MAE|
|---|---:|---:|---:|---:|
|Population|.681|.529|.698|.155|
|Population and distance|.674|.463|.695|.143|
|Distance with arrival correction|.677|.468|.697|.145|
|Individual recipient|.689|.463|.709|.150|

The distance contrast was −.0073 [−.0195, .0051] in waveform error and −.0117 [−.0232, .0001] in gain MAE. Both intervals include zero. An exact assignment is informative in the simulator, but the benefit of retaining more labels was not reliably realized at this budget. A useful next architecture would share event processing across cells, preserve proximal–distal pairing at each cell and explicitly exchange information along known connectivity.

### 5. Uncertainty and probabilistic simulation

At nominal 90%, H's adaptive simultaneous band covered 58/64 with mean full width .01414 nA m versus 63/64 and .01596 for the constant band. Width fell 11.4% while coverage also fell. Median absolute peak was .00661. Nominal C covered 62/64 at adaptive width .01895. B covered 56/64 at .01338. On double pulses the adaptive H and B coverages fell to 23/32 and 20/32. Keeping the lower-spread half raised B risk from .730 to .763. Thus the band can be sharper, but still wide relative to the signal, and disagreement is unreliable for triage.

For C, generating 32 trajectories per setting exposed a distinction between fitting the conditional mean and generating variability. Scores below use eight independent target trials at 32 new settings. Lower scores are better. The fit ensemble contains only three members.

|Predictive distribution|Variance ratio|Covariance error|Energy score|Pointwise CRPS|
|---|---:|---:|---:|---:|
|Mean alone|0|1.000|.01732|.001267|
|Fit ensemble|.002|.999|.01698|.001241|
|Independent residuals|1.096|.887|.01283|.001027|
|Correlated residuals|1.076|.608|.01275|.001027|
|Resampled events through B|.299|.651|.01341|.000977|
|Aligned neighbors|.994|.289|.01265|.000920|

The simple neighbor distribution had the lowest observed energy score and CRPS. Its power ratio was .961. The B resampling model reproduced .472 of target power. Its mean response was relatively good, yet it underestimated variation. The prediction ensemble captures only differences between fits. Eight target repeats give noisy covariance estimates, and the empirical pointwise 90% neighbor interval covered 86.4%. No superiority test or evidence of calibrated multimodal trajectory generation follows. Diffusion remains unjustified here.

### 6. Mechanistic validity

At the Phase I fixed event schedule, H had better grid waveform error than B (.782 versus .842) and worse off-grid gain MAE (.184 versus .155). Nominal C gave .139. A was matched to the schedule and reached .100 versus .090 for the HNN bank. Fresh HNN replays of continuous posterior means had mean relative errors .406 for A and .802 for B on the first noise draw. The HNN posterior had more than one local grid peak above .05 mass in 63% of aggregate trials, a discretization-dependent ambiguity diagnostic.

Across the independent 64 randomized schedules, B improved gain MAE to .177 versus .208 for C, paired difference −.031 [−.049, −.014]. The prior center scored .206. Excitation improved from .176 to .119. Inhibition changed only from .241 to .235. New HNN simulations at 128 fitted settings gave replay errors .631 versus .764. The reversal across schedules cautions against a claim based on a single common random seed. A matched simulator likelihood for every mixed schedule was not enumerated.

The median smaller singular value of the noise-scaled aggregate finite-difference matrix was 23.18 in HNN, 5.77 in A, 1.03 in B and 2.31 in H. Neural likelihood surfaces suppress local distinctions. At the tested grid the superficial dipole was invariant to deep inhibition, consistent with the absence of an ascending L5 pathway in this circuit. Surrogates learned small false dependencies. Averaging their superficial output over inhibition removed that dependency but did not improve aggregate inference. Restoring one correct invariance cannot restore missing deep sensitivities.

![Simultaneous interval width and coverage, and inference at a common event schedule.](figures/inference.png)

This distinction parallels NeuroTwinBench's emphasis on matching mechanistic ground truth. Its layer-specific edge recovery results cannot be directly transferred to these gain estimates. Here HNN L2/3 alone gave .172 MAE, L5 alone .090, both layers .085, denser aggregate .076 and a four-component PCA likelihood .104. The PCA test is inspired by Tolley et al., without claiming a comparison to a retrained neural posterior. The Phase I equal-count result stands. Evidence does not establish that additional stimulation beats denser recording. The accuracy gate failed, so we did not optimize stimulation with the surrogate or expand to larger circuits.

## Cost and reproducibility

On the same CPU host with eight visible CPUs, one numerical thread per worker and no available CUDA, rechecked warm HNN construction and simulation took a median 509 ms. B took 1.32 ms with event timestamps provided and 5.25 ms including exact event reconstruction, approximately 97-fold raw latency reduction in the latter case. Batch 32 took 4.41 ms per case including reconstruction. H took 5.48 ms at batch one with reconstruction. The model emits sampled dipoles only. Event reconstruction is independent of NEURON but dominates latency.

The new study consumed 3,218 summed simulation worker-seconds and 1,031 summed training seconds over 47 fits. Process peaks were about 140 MiB for simulation and 730 MiB for training. Concurrent runs shared hardware. Charging measured training, validation and calibration simulation times including reused records (1,603 s) and B ensemble training (35 s) yields a rough serial parity point near 3,250 calls. This mixes generation under contention with warm isolated timings and excludes research overhead. There is no accuracy-qualified speedup. Raw data, fitting histories, code, split definitions and bootstrap summaries are available in the [artifact map](README.md).

## Limitations and next decisions

These are synthetic outcomes for one reduced mesh, two gains and a restricted drive family. The old ID cases have been examined before. Spatial replication was separated after the initial discovery. All architectural comparisons are bounded screens, most ablations use one fit and no multiple-comparison correction was applied. The new tests are too small to assert general cortical validity. Phase II did not address four or more free parameters, randomized topology, patient observations or 270-cell transfer.

The next decisive experiment is a cell-shared, connectivity-aware operator tested against the same event swaps, including matched recipient and crossed recipient inputs. Evaluate it on independent seed and circuit families before adding biological degrees of freedom. For current inverse use, retain HNN validation and integrate over latent event assignments when assignments are unavailable. The present results justify a better representation experiment. They do not justify replacing HNN for scientific design.

## Supporting references

The [literature review](REVIEW.md) contains primary links and a transfer audit. [Mathematical appendix](METHODS.md), [initial failure audit](AUDIT.md), [protocol amendments](protocol.md) and [archived results](results/) document the analysis.
