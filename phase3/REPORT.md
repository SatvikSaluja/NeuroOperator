# Recipient identity, cortical dynamics and the limits of one-hop propagation

## Abstract

Can a model use the identity of each externally stimulated cell to predict the consequences of changing its inputs? We held population event lists fixed and reassigned their recipients in 64 previously unseen HNN-Core simulations. Response changes were substantial. A directed temporal graph model predicted just 6.3% of their RMS magnitude and performed worse on individual waveforms than the Phase II hybrid. A second approach ran the same circuit at twice the integration step and learned a correction. Mean relative error fell from 0.385 for the coarse solver to 0.274, including a circuit-specific constraint that prevented false upper-layer responses to deep inhibition. The corrected model tracked reassignment effects, yet its advantage over coarse integration for gain recovery was inconclusive. The strongest evidence concerns the value of approximating circuit dynamics before learning a correction.

## Question and study design

Phase I associated nominal stimulation with substantial hidden variability. Phase II reduced the estimated hidden fraction from 72.6% to 31.9% with pooled events and to 12.7% with additional spatial information, without a corresponding fitted improvement. Its gain recovery improved from 0.208 to 0.177 with events, but learned responses included biologically absent dependencies. These earlier estimates motivate three separate tests. Does the representation distinguish interventions? Does the fitted model predict their consequences? Do those predictions provide enough information to infer the underlying mechanism?

We retained the Jones circuit on a 3 × 3 mesh with 24 cells, the earlier 1,024 training and 40 validation cases and both gains. Gain a scales proximal AMPA and b scales L5 basket to L5 pyramidal GABA-A. The 64 new cases independently sample gains uniformly over [0.6, 1.4] and proximal and distal timing over [22, 30] and [47, 57] ms, with new external event streams. They test interpolation across schedules on one circuit. Each has a paired reassignment within each of seven drive/recipient groups. Perturbations hold external events fixed. The reference integrates at 0.025 ms over 80 ms. We score 1 ms samples of upper and deep current dipoles and their sum in nA m. All cases enter the comparisons.

The prospective criterion in ../docs/plans/phase3/PLAN.md requires a negative upper 95% confidence bound for graph minus historical hybrid error and benefits over matched controls. The primary endpoint averages per-case Euclidean residual norm divided by reference norm. Percentile intervals resample schedules with the pairing intact, averaging noise draws within schedule. They describe case variability conditional on fitted ensembles. The secondary comparisons are exploratory, without multiplicity adjustment. The separate upper correction and smaller inverse study followed inspection of failures on these cases and need independent replication.

## Connectivity and model controls

We expanded pinned HNN connectivity into a directed contact table following the design of Saluja's connectivity DataFrame work. The installed revision exposes grouped connections. We enumerated actual source–target pairs, receptor, target sections, distance, Gaussian-adjusted weight and delay before integration. The 1,521 contacts include 102 external contacts. Contacts on distinct sections remain distinct in the table but their effects are summed in the encoder. The model knows external events, cell class, position and gains. It never sees endogenous spikes, voltages or reference outputs at inference.

A causal arrival proxy uses attenuated receptor weights, external transmission delays and rise and decay kernels. It approximates synaptic input without solving membrane dynamics. A shared encoder sees present and 2 ms lagged features and cell geometry. Each cell emits a learned scalar. For receptor r, the message at recipient i is the sum over sources j and delay bins d of A(r,d,i,j) times the source signal at t−d. We split delays over 1–3 ms bins and normalize by receptor. This one propagation step precedes four population means and a shared causal temporal decoder with five width-32 convolutions, kernel size five and dilations 1, 2, 4, 2, 1. Relabeling nodes and edges together leaves the output invariant. Moving events alone changes their biological recipients. This is a discrete spatiotemporal operator on a fixed graph. Mesh transfer is untested.

The graph lacks a directed path from L5 to L2. Accordingly the upper readout cannot see deep features or b. This constraint must be rechecked for any other circuit. Each variant has 26,669 registered parameters, with some paths unused in controls. Seeds 11, 29 and 67 each received 800 AdamW updates, batches of 16, cosine decay from 0.003 to 0.00015, clipping at one and validation every 40 steps. Training minimizes layer-normalized squared error. We select by validation aggregate relative error and average predictions. H is a historical benchmark with a different budget and temporal architecture. The matched variants isolate message passing more directly.

|Input or intervention|Mean relative error|
|---|---:|
|Phase II nominal FNO C|0.853|
|Phase II event FNO B|0.720|
|Phase II hybrid H|0.678|
|Pool before learning|0.769|
|Weighted external proxy as source|0.783|
|Recipient encoder without communication|0.768|
|Instantaneous graph|0.800|
|Within-class shuffled sources|0.792|
|Directed delayed graph|0.795|
|Graph with paired waveform examples|0.806|
|Graph with additional change loss|0.804|

Graph minus H was +0.117 [0.092, 0.142]. Graph minus recipient-only was +0.027 [0.020, 0.034]. Delays helped slightly versus instantaneous messages (−0.0046), but shuffling altered the operator by 33% in relative Frobenius norm and slightly improved error. Upper/deep errors were 0.525/0.805 versus H at 0.516/0.687. Peak latency error rose from 15.36 to 18.8 ms. The primary gate failed. We stopped this family without adding graph Fourier layers or enlarging the circuit.

## Recipient intervention as a diagnostic

For paired responses Y and Y′ let Δ = Y′ − Y. The hidden fraction is sum ||Δ||² divided by sum (||Y||² + ||Y′||²). Under independent, exchangeable random assignments conditional on the pooled lists, the conditional expected squared difference equals twice the conditional variance trace. Otherwise the ratio describes this specific intervention. It was 0.308 [0.261, 0.358], consistent with Phase II's 0.319. With the same denominator, summed squared residuals across both members gave 0.622 for graph, 0.430 for H and 0.068 for the constrained correction. This fraction cannot be subtracted from mean per-case relative error. Models that know assignments can beat the pooled information limit.

Change skill equals one minus sum ||predicted Δ − Δ||² divided by sum ||Δ||². Zero means parity with predicting no effect. H is invariant by construction. Graph skill was −0.0017 [−0.008, 0.004], upper/deep 0.008/−0.003. Mean cosine was 0.021 and sign agreement 51.6% where true absolute changes exceed that case's RMS. Graph predictions barely moved. The information survives encoding but contributes little to the learned response. One scalar message and early pooling may discard nonlinear recurrent effects. The experiment cannot separate this explanation from limited data or optimization.

![Matched event interventions](figures/recipients.png)

## Sensitivity and finite perturbations

We used central differences [Y(g+h) − Y(g−h)]/(2h) on 24 new schedules and four-corner mixed differences on 16. On 48 training schedules, paired variants replace every fourth batch with four cases and their four axial perturbations at h = 0.04. The change loss adds twice the mean squared difference between plus and minus normalized residuals. It supervises finite changes without division by h. The paired waveform control has identical access to the extra simulations.

Graph automatic derivatives agree with its own h = 0.001 differences to relative discrepancies 0.00020 and 0.00091 for a and b. Yet against detailed h = 0.04 responses their norm ratios are 0.119 and 0.045, cosines 0.222 and 0.103 and relative discrepancies 0.980 and 0.996. Mixed response magnitude is only 1.1% of reference. Paired and change supervision produce discrepancies 0.982/0.996 and 0.983/0.996. Differentiating the fitted mapping accurately does not validate its sensitivity.

Even HNN at h = 0.01 versus 0.04 gives norm ratios 2.03/1.84 and cosines 0.527/0.505. We interpret these as scale-dependent perturbations, without claiming smooth simulator derivatives. H invents an upper response to b of RMS 0.0000841 nA m per gain. Both the detailed simulator and masked graph give zero.

![Gain perturbations](figures/mechanism.png)

## Physical approximation and learned discrepancy

On eight training cases, doubling the integration step to 0.05 ms gave error 0.380, compared with 0.815 at 0.10 ms. We retained 0.05 ms. This alternative still runs HNN. Its two layer traces contain the consequences of recurrent integration, making this a different information and cost regime.

We paired 256 coarse training runs with archived fine targets. The joint model learns the fine trace directly or adds a learned residual to the coarse trace. Both use training RMS normalization, width 16, local five-tap convolutions and a 12-mode Fourier layer, three seeds, 500 updates, batch 32 and validation every 20 updates. The correction operates on complete trajectories and is offline. Joint correction introduced a false upper b response of 0.0000592. We therefore retained its deep output and trained a separate upper residual using only the coarse upper trace. This removed that dependency exactly.

|Method|Mean relative error|Cases below 0.40|Cases below 0.20|
|---|---:|---:|---:|
|Coarse HNN|0.385|43|0|
|Nine-tap linear filter|0.310|56|4|
|Direct neural mapping|0.285|58|8|
|Joint residual|0.274|58|14|
|Constrained residual|0.274|58|14|

A scalar rescaling achieved 0.380. The constrained mean was 0.274 [0.253, 0.296], improving over coarse by 0.111 [0.097, 0.126] and over linear by 0.036 [0.029, 0.043]. Its difference from joint was 0.00006 [−0.00022, 0.00036]. Upper/deep errors reached 0.161/0.279. Peak latency error fell from 5.92 to 4.13 ms, but relative peak error rose from 0.082 to 0.097 and power error from 0.069 to 0.100. Better trace agreement can mask amplitude distortion.

Reassignment skill rose from 0.669 coarse to 0.803 [0.774, 0.829], paired improvement interval [0.111, 0.161]. Upper/deep skill reached 0.843/0.802, RMS amplitude ratio 0.900, cosine 0.887 and strong-change sign agreement 97.7%. At h = 0.04, corrected response norm ratios were 0.946/0.878 and cosines 0.892/0.592. Relative discrepancies of 0.455/0.856 still leave considerable uncertainty about inhibition.

## Inference and independent replays

We observed aggregate dipoles every 4 ms from 20 through 72 ms with 16 independent Gaussian noise draws per case (SD 0.001 nA m). A uniform 8 × 8 gain grid from 0.65 to 1.35 defines the discrete prior. We weight candidates by observation likelihood and use posterior means. Event-aware candidates reuse each observation's external inputs. The empirical kernel comparison searches stored training responses without matching schedules. Neither grid discreteness nor surrogate discrepancy is resolved by adding more noise draws.

|Estimator|Mean absolute gain error|
|---|---:|
|Prior center|0.194|
|Empirical kernel|0.180|
|Nominal FNO|0.186|
|Event FNO|0.173|
|Hybrid|0.163|
|Recipient only|0.174|
|Graph|0.175|
|Change supervision|0.180|

Graph minus prior was −0.020 [−0.043, 0.004] and graph minus hybrid +0.012 [−0.004, 0.029]. Graph errors were 0.151 for excitation and 0.198 for inhibition. Nominal 90% marginal intervals covered 50.0% and 74.5%. Restricting the diagnostic to 47 cases inside grid support gives 58.6% and 90.8%. We retained all cases in the primary analysis.

Detailed HNN replays at first-draw posterior means gave waveform errors 0.614 graph, 0.562 H, 0.715 C, 0.634 B and 0.621 change supervision. In seven graph cases replay error was below 0.25 while mean absolute gain error exceeded 0.15. A close replay alone is weak evidence for correct mechanism.

The follow-up used the first 24 schedules and identical 4 × 4 grids from 0.7 through 1.3 for all methods. Within this smaller budget H scored 0.150, graph 0.169, coarse 0.111 and constrained 0.107 (0.048/0.166). Constrained minus coarse was −0.0044 [−0.0197, 0.0112]. Detailed first-draw replay error fell from 0.445 to 0.415 with difference interval [−0.093, 0.048]. Marginal coverage was just 14.1%/33.6% for constrained. The coarse grid and overconfident likelihood preclude calibrated inference. These results must remain separate from the 64-case study.

![Recovery and replay](figures/inverse.png)

## Cost, limitations and decision

On an Intel Core Ultra 7 155H with eight visible logical CPUs and one numerical thread per worker, warm single-case medians were 558 ms detailed and 316 ms coarse. Adding 1.10 ms for constrained correction gives about 1.76× acceleration including coarse simulation. Graph inference took 3.31 ms with timestamps or 8.11 ms including reconstruction, about 69× at inadequate fidelity. No GPU comparison was made. The 33 fits consumed 1,264 summed worker seconds and 1,872 new simulations 1,819 seconds. These totals exclude earlier phases and are not wall times. At roughly 0.241 seconds saved per query, recovering even 3,083 worker seconds would require about 12,800 queries under similar conditions.

The strongest result is that the coarse solver already preserves much of the recipient effect. Learning a correction improves that effect and waveform accuracy, with mixed biological fidelity. The standalone graph failed, and correcting the coarse solver has no established gain-recovery advantage. The mean 0.20 target remains unmet. We withhold surrogate-driven design, higher-dimensional inference and scaling. The next discriminating test would retain recipient states through multiple recurrent updates and measure change skill before pooling. An independent cohort should test the constrained correction and an observation model with estimated approximation covariance before using inferred gains to rank experiments.

See REVIEW.md for references and README.md for the executable record.
