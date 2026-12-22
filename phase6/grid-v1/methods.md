# Transferring a residual correction across integration steps

[Prospective comparison](plan.md) · [Test metrics](summary.csv) · [Paired differences](paired.csv) · [Per-schedule data](cases.csv) · [Offline explorer](index.html)

## Results on 64 unseen schedules

**The clock input helped the neural model extrapolate. The scaled numerical solver still won on 62 of 64 schedules at 320 steps/ms.** The paired mean difference, clock-aware minus F20Scaled, was +0.001256 relative L2 (95% bootstrap interval +0.000805 to +0.001879). This rejects the proposed advantage for this architecture and training budget. Results at different grids use different reference solutions. They do not measure distance to an exact continuous solution.

| Steps/ms | Q2 | Blind CNN | Clock CNN | Scaled CNN | F20Scaled | Linear on F20Scaled |
|---:|---:|---:|---:|---:|---:|---:|
| 40 | .057419 | .053880 | .051631 | .051860 | .010974 | .010951 |
| 80 | .014884 | .015487 | .014013 | .013887 | .003380 | .003410 |
| 160 | .002944 | .009450 | .002993 | .002747 | .001155 | .001151 |
| 320 | .001168 | .010056 | .001824 | .001181 | .000568 | .000560 |

![Error across integration resolutions](grid.png)

At 320 the blind correction amplified mean Q2 error by 8.6×. Scaling nearly removed that penalty. The additional seven-tap filter on F20Scaled reduced error by 0.00000787 (exploratory interval −0.00001163 to −0.00000373 for the signed difference). The same filter worsened interpolation at 80. This small gain does not justify a general claim of improvement. Total Q2 spike count matched HNN on all 64 cases at 320, even though its largest waveform error was 0.01439. Counting spikes alone cannot establish timing or waveform fidelity.

On eight matched perturbation cases at 40 steps/ms the clock CNN had relative errors of .074 for reassignment, .077 for excitation and .169 for inhibition. F20Scaled gave .010, .017 and .033. The clock CNN recovered almost exactly the overall excitatory response magnitude while still missing its shape. At 320 both methods had errors below .002 on these three contrasts. These values describe the tested local perturbations and cannot establish parameter recovery.

Nine neural fits consumed about 35 summed training seconds. A fresh retraining of clock seed 11 reproduced all validation values and selected weights exactly. The audit reloaded checkpoints and recomputed all 64 primary differences. We generated 496 primary and development reference trajectories plus one extra pilot, and 80 perturbed references. The [cache manifest](cache.sha256) also covers paired coarse files and ten fitted artifacts. The interactive page includes all schedules and compares point estimates after seed averaging.

## What changes with resolution?

The 24-cell Jones circuit receives proximal and distal evoked events. The excitatory gain multiplies proximal AMPA weights and the inhibitory gain multiplies the layer 5 basket-to-pyramidal GABA-A connection. Timing and gains vary independently. Each schedule keeps its event seed, cell assignments and parameters across all reference grids. A reference at n steps per millisecond uses HNN-Core with dt = 1/n ms over 80 ms. Only the common samples at 0 through 79 ms enter scoring. This experiment changes the numerical resolution of the underlying integration while keeping the output grid fixed.

Q2 uses the Phase V C++ solver with a fixed maximum step of two reference ticks. F20Scaled applies the locked F20 coefficients multiplied by 40/n inside the numerical update. Every neural prediction pays for Q2. The temporal network receives the two layer dipoles, their backward differences and the four known continuous schedule parameters. Only the clock-aware model also receives log₂(n/40). The other arms fill that channel with zeros. Quadratic scaling multiplies the learned residual by (40/n)², testing an assumed error law. Threshold crossings can violate a smooth error expansion.

The loss for one schedule is the sum of squared aggregate residuals plus 0.25 times the sum of squared layer residuals, divided by the squared norm of the aggregate reference. Each seed is scored separately before averaging. The convolution uses samples on both sides of an output time, so this is an offline correction. No fine-solver spikes or voltages enter the prediction.

## Comparisons

The 96 training and 24 validation schedules use two resolutions. Test schedules 120–183 were generated separately. A fixed seed reproduces identical parameters and exogenous events for each comparison. The primary paired interval resamples schedule IDs. It describes schedule variability conditional on the fitted models. Finer grids reuse the same cases. Relative L2 is computed per aggregate dipole, then averaged. The spectral endpoint uses relative L2 of non-DC Fourier power vectors. Latency uses the largest absolute excursion on the 1 ms output grid. The error columns for L2 and L5 refer to cortical layers.

As an exploratory control we also fit seven-tap linear filters to Q2 or F20Scaled, with terms proportional to (40/n)² and (40/n)³. A two-solve control includes their instantaneous difference and a scaled difference. Ridge penalties are selected using validation only. This comparison was added after neural validation. [Validation](linear_validation.csv) · [Test](linear.csv)

For eight schedules we evaluate the change in aggregate dipole under a within-population permutation of recipient event assignments. The two gains use central differences with step 0.04. Some perturbations extend beyond the training range. Effect errors divide the norm of the predicted minus reference change by the norm of the reference change, pooling across schedules and time before averaging seeds. These diagnostics probe sensitivity at finite perturbations, without establishing identifiability. [Effect table](effects.csv)

## Reproduction

Run `bash phase6/grid_run.sh` from the repository root after environment setup. The original run overlapped training and perturbations with generation. The rerun script stages them sequentially to reduce contention. Three reference workers and one compiled-solver worker handled the main queue. The separate perturbation worker started after compiled generation. The one-thread training job also overlapped reference solves. File-level caches resume completed simulations and fits. Use a fresh output directory if changing code or controls. The grid comparison depends on the Phase V solver assets and locked coefficients. Hashes include local timings. One extra 320-step pilot on training ID 0 is excluded from training and test evaluation.

Recorded CPU times include network construction and reference solving, or compiled integration plus amortized feature construction and prediction in a batch of 64. They exclude training, model loading and disk I/O. Queue contention, warm caches, compilation and different hardware can change these ratios. The faster timing of a less accurate approximation does not establish a replacement for the reference.

### Sequential CPU replay

After the primary analysis, we timed the first eight test schedules separately after one warm-up per grid. The repeated HNN and compiled outputs matched the original arrays exactly. At 40 steps/ms HNN averaged 526.8 ms and F20Scaled 26.4 ms (19.95×). At 320 steps/ms HNN averaged 3804.1 ms and F20Scaled 211.3 ms (18.00×). These ratios compare a specialized compiled solver with the HNN Python workflow. They do not measure the benefit of neural learning.
