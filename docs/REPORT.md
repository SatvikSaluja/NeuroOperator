# Fast dipole prediction and uncertain circuit recovery

*NeuroOperator • Independent computational study • December 2026*

## Abstract

Can a neural operator replace cortical simulation when the target is a circuit mechanism? We evaluated 1,444 HNN-Core simulations of a small Jones circuit and trained 36 networks. With nominal drive envelopes and hidden event jitter, a Fourier neural operator (FNO) ensemble achieved mean aggregate relative L2 error 0.855 across 48 held-out cases, far above a 0.25 target. The corresponding multilayer perceptron (MLP) error was 0.868. Fixing the event seed brought errors to 0.452 and 0.627. A validation-selected ensemble covered 45 of 48 entire aggregate traces at nominal 90% coverage, with a band radius larger than the median signal peak. In a separate two-gain inversion, a simulator library recovered excitation more reliably than inhibition. At equal observation count, a second stimulation protocol and denser sampling gave similar off-grid recovery. Fast inference did not establish a scientifically adequate substitute for simulation.

## Introduction and research gap

The inverse use of a forward model imposes a demanding criterion. It must preserve the differences between plausible mechanisms at the measured times. A waveform can look credible yet misrepresent those differences. Conversely, a high single-trial error may partly reflect variability that cannot be predicted from an experimental schedule.

Li and Kovachki and colleagues developed shared operator weights across discretizations. Ghafourpour and colleagues, including Duruisseaux, Anastassiou and Anandkumar, evaluated neuron-level membrane dynamics and spikes. Tolley, Rodrigues, Gramfort and Jones already demonstrated the importance of local recovery and posterior predictive checks in HNN. The present question is how hidden event timing and the use of a substitute forward likelihood interact with practical gain recovery. This is a focused benchmark. We make no priority claim. See the [literature matrix](REVIEW.md) for source coverage and comparisons.

## Mathematical formulation and methods

The simulator produces two layer traces $Y=S(\theta,u,\epsilon)$, where $\theta=(a,b)$ scales incoming proximal AMPA and recurrent L5 basket-to-pyramidal GABA-A weights. Two time-dependent curves $u$ describe nominal event envelopes. Randomness $\epsilon$ determines cell-specific drive times. The network estimates $G(\theta,u)$ by layer-normalized squared error. A sum gives the aggregate. The best unrestricted squared-error predictor is the conditional mean. Its single-trial residual variance need not vanish.

For sparse readings $z=HY+\eta$ with independent Gaussian noise, use a uniform prior on 64 gain pairs. At fixed seed the candidate log weights are $-\|z-HF_i\|^2/(2\sigma^2)$ up to a constant. Compare HNN and learned banks $F$ at the same candidates. The posterior mean estimates gains. The highest probability candidate is replayed using its stored HNN waveform. Continuous gradient estimates receive fresh HNN simulations. [Full methods](../METHODS.md) specify masks, losses, schedules, timing, numerics and all evaluation criteria.

## Experimental setup

A four-run pilot on a 3 by 3 pyramidal mesh took 0.90–1.02 s per run. Lowering each gain separately from 1 to .6 changed the two-layer trace by relative norms 1.42 and 1.15. Repetition was exact. These one-at-a-time observations established sensitivity only.

The randomized study used 256 training cases, 40 validation, 48 calibration and 48 independent-design ID cases. Each shift used 32 new settings. A paired seed cohort reused the 48 ID settings. We subsequently added six more repeats per case and a common-randomness control. Independent here refers to separate split designs. Cases within each Latin hypercube are stratified. Simulations used .025 ms steps. Models trained on 80 samples at 1 ms spacing. The fine test used 160 observations from the same underlying integration. Three optimization seeds per neural architecture shared the data. Scores below use ensemble means.

An audit identified overlapping cell-level random streams within the first design. We regenerated affected simulations with separated seed ranges and refit all randomized models. We also standardized validation selection to aggregate relative error. The original FNO ID error was .894 versus .890 for the MLP. The direction changed, and neither comparison clearly separated the methods. All subsequent results use the corrected design. This is an exploratory analysis. The [audit record](PHASE_I.md) describes the retained first run.

## Results

### H1 and H2 — Prediction and transfer

Mean aggregate relative L2 error, lower is better. A prediction identically zero scores one.

|Model|ID|Fine|New seed|Delayed|Double pulse|High gain|
|---|---:|---:|---:|---:|---:|---:|
|Mean curve|.939|.938|.939|1.080|.961|.916|
|Ridge|.883|.882|.892|1.053|.955|.827|
|PCA ridge|.889|.888|.899|1.062|.954|.832|
|MLP|.868|.865|.880|1.126|1.147|.844|
|CNN|.904|.978|.908|.975|.951|.893|
|DeepONet|.862|.859|.859|1.161|1.125|.838|
|FNO|.855|.852|.858|.949|.921|.775|
|FiLM FNO|.862|.859|.866|.956|.927|.859|
|Smaller FNO|.858|.855|.859|.946|.928|.814|
|Four modes|.857|.854|.860|.968|1.125|.797|
|Half training set|.862|.858|.865|.971|.939|.790|
|Gains hidden|.874|.872|.878|.948|.921|.797|

The full FNO ID case-bootstrap interval was [.823, .887]. Its difference from ridge was −.028 [−.050, −.003], and from the MLP −.013 [−.030, .002]. **H1 failed the absolute accuracy gate.** H2 received conditional support. Compared with MLP, delayed-drive error decreased by .177 [decrease .089–.273] and double-pulse error by .226 [.162–.293]. Fine-grid advantage over interpolated MLP was unclear [−.029, .003]. DeepONet transferred poorly to shifted inputs despite a flexible output basis. High-gain relative error can fall when the denominator grows. These contrasts do not establish unrestricted extrapolation.

![Forward error by regime and direct simulator inversion with case bootstrap intervals. Grid denotes exact prior support and off denotes continuous test gains.](../figures/comparison.png)

### Ablations and failure diagnosis

Gains hidden versus supplied changed ID error little, with a paired FNO-minus-blind interval [−.042, .005]. Four modes performed similarly on ID but degraded sharply with a second pulse. Reducing data also reduced optimization steps. The small model changed width and depth simultaneously. These are capacity and budget checks, without isolation of every factor.

Across eight trials at each ID condition the mean pointwise sample variance was 3.73 × 10⁻⁶ (nA m)², about 72.6% of mean squared aggregate signal. Full FNO single-trial MSE across those repeats was 3.82 × 10⁻⁶. Evaluating the same FNO against averages of 1, 2, 4 and 8 trials yielded relative errors .855, .756, .667 and .571. Ridge reached .698 on eight-trial averages. Thus stochastic variability explains much squared error, while substantial error remains against a less noisy target.

At one fixed event seed, ID error was .833 for ridge, .627 for MLP, .452 for FNO and .813 for the gain-blind FNO. The FNO–MLP difference was −.174 [−.206, −.142]. Shared random numbers expose reproducible gain effects. This experiment changes training and evaluation together. Its one realization does not estimate performance across possible fixed schedules.

### H3 — Biological fidelity

The full randomized FNO had aggregate correlation .506, RMSE .00191 nA m, L2/3 relative error .784, L5 error .861, mean absolute peak-time error 23.1 ms, relative peak amplitude error .541, spectral power error .696 and absolute cross-layer correlation error .166. The mean dominant-bin miss of 43.5 Hz is a descriptor of an 80 ms transient. It cannot diagnose a sustained rhythm.

In the fixed control seven FNO predictions met the individual .25 error threshold. One missed peak time by over 2 ms. Case 8 scored .215 yet missed by 11 ms. This illustrates H3, with too few good cases to estimate failure prevalence reliably. No inference about population spike geometry follows from two dipoles.

![Selected case 8, with nominal timing on the left and the common-seed control on the right.](../figures/traces.png)

### H4 — Parameter recovery

The table uses 14 aggregate observations, noise SD .001 nA m, 16 noise draws per truth and a fixed event schedule. Off-grid tests use 32 settings absent from the library. Gain MAE averages absolute errors of both posterior-mean coordinates. Replay compares the full clean aggregate to HNN at the MAP estimate. Coverage is for a nominal 90% discrete highest-mass set on grid.

|Bank or control|Grid MAE|Off-grid MAE|Off-grid replay relative L2|Grid coverage|
|---|---:|---:|---:|---:|
|Prior center|.200|.175|—|—|
|Random eight HNN candidates|.163|.152|.599|.121|
|HNN, all candidates|.055|.090|.317|.954|
|Ridge|.183|.166|.939|.767|
|Full randomized FNO|.171|.163|.889|.485|
|Four-mode randomized FNO|.160|.146|.868|.446|
|Fixed MLP|.135|.116|.576|.627|
|Fixed FNO|.114|.109|.439|.796|

Matched HNN off-grid MAE was .090 [.075, .107]. Excitation error was .043 and inhibition error .138. The advantage on grid reflects inclusion of truth in the bank. The randomized surrogate targets a mean response but the inverse experiment conditions on one event schedule. The fixed FNO removes part of this mismatch and still loses coverage. A projected three-start Adam fit through the randomized FNO produced off-grid MAE .222 and fresh simulator replay error .988 for the first noise draw. Mean errors by start were .226, .227 and .225. More aggressive fitting of an inaccurate response surface did not fix inversion.

In 10.9% of off-grid HNN posterior-mode replays, waveform error was below .25 while mean absolute gain error exceeded .15. This joint frequency counts all truth/noise combinations. The thresholds are descriptive. The deliberately selected grid pair below differs by .10 in excitation and .30 in inhibition. Its symmetric relative waveform distance was .123 at distal timing 52 ms and .094 at 32 ms. H4 is supported as a practical failure mode, without establishing structural nonidentifiability.

![Closest separated pair on the first protocol. Labels show excitation and inhibition multipliers.](../figures/ambiguity.png)

### H5 — Uncertainty

The validation-selected four-mode model achieved ID coverage .500, .813, .938 and .958 at nominal .50, .80, .90 and .95. Its 90% whole-curve radius .00916 nA m exceeded the median absolute peak .00692. Coverage was 30/32 for delayed drives, 32/32 for high gains, 25/32 for double pulses and 44/48 for fresh seeds. Retaining the least-disagreeing half increased ID error from .857 to .878. The full FNO covered 43/48 at .90, with half-retained risk .881 versus .855 overall. Fixed-seed FNO covered 48/48 with radius .00574. The ID coverage gate passed. Selective reliability and inverse calibration did not. This matters because a broad forward band gives no direct guarantee about likelihood ratios.

![Empirical whole-curve coverage and selective risk for the validation-selected model.](../figures/uncertainty.png)

### H6 — A simulator-only comparison of measurement choices

Since H1 failed, no surrogate-designed stimulation was endorsed. Instead we compared a small predefined family directly in HNN. At .001 nA m noise, off-grid MAE was .114 for an early window, .103 for the second protocol alone, .090 for the original, .085 for both layers, .077 for two protocols and .076 for denser original sampling. Relative to single, the two-protocol difference was −.0127 [−.0213, −.0047]. At equal count the two-protocol minus dense difference was .0014 [−.0076, .0108]. On-grid dense did better than both by .018 [.012, .025]. On-grid mean posterior entropy decreased from .919 nats for single to .762 for both and .462 for dense. At threefold noise, off-grid single, both and dense MAE increased to .122, .110 and .103. More readings helped. The evidence does not show a special benefit from varying distal timing at a fixed sample budget. This is a restricted mask comparison, without an optimality claim.

## Computational performance

Intel Core Ultra 7 155H, eight visible CPUs, approximately 27 GiB RAM, one numerical thread per worker, no available CUDA device. A separate sequential check measured median 786 ms for HNN construction and simulation after warm-up and 1.43 ms for a warmed three-member FNO including feature creation, scaling and aggregation. This is roughly 550-fold raw throughput at batch one. Batch 32 cost .181 ms per case. MLP took .482 and .030 ms respectively. The methods emit different information. HNN also produces spikes and integrates at finer resolution.

The main 664 records cost 699 summed worker-seconds. All 1,444 reference records sum to 1,481 worker-seconds. Main neural fits consumed 130 summed elapsed seconds and fixed fits about 23 more. These totals exclude the superseded run, environment setup, analysis and verification. Parallel work overlaps. Per-process peak observed RSS was approximately 140 MiB in main simulation and 633 MiB in main training. This is not pooled peak RAM.

The full FNO ensemble used 18.5 training seconds. Charging 315.4 measured worker-seconds for training, validation and calibration data, serial cost parity occurs around $(315.4+18.5)/(.786-.00143)\approx426$ queries. For 1,000 queries this gives about 335 s versus 786 s, a modeled 2.34-fold benefit excluding model selection, test data and replay. Load varied during generation. **No accuracy-qualified break-even was demonstrated.**

## Discussion, limitations and future work

The most consequential control was fixing event timing. It changed the apparent value of conditioning on biological parameters. In the inverse task, knowing the correct model still left substantial uncertainty about inhibition. A useful surrogate must preserve differences between settings as well as average traces.

The circuit is deliberately small, connectivity fixed, perturbations local, schedules restricted, priors synthetic and observations idealized. Inverse comparisons use one common seed and assume independent Gaussian errors without process discrepancy. No patient, human recording, realistic instrument or alternate morphology was tested. No independent replication of all fitted models or literature results was conducted. The initial reseeding correction, common-seed follow-up and multiple unadjusted comparisons make replication important.

The next experiment should condition on actual event trains and compare against repeated-trial mean training at equal simulation cost. Vary random schedules and mesh independently. Estimate observation and simulator discrepancy on independent calibration circuits before attempting continuous posterior estimation. A useful design benchmark would optimize expected information under that validated likelihood and compare against equal-cost dense sampling in fresh HNN circuits.

## References and evidence

The [annotated references](REVIEW.md) include the operator, neuron, HNN, SBI, uncertainty and experimental design sources. [Methods](../METHODS.md) and [repository guide](PHASE_I.md) specify reproduction. Numerical sources include [forward results](../out/forward.csv), [fixed control](../out/fixed.csv), [inverse results](../out/inverse.csv), [coverage](../out/coverage.csv), [paired contrasts](../out/statistics.txt) and [verification](../out/verification.txt).
