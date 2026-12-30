# When does an accurate neural surrogate select a useful experiment?

**Exploratory study, December 2026.** A surrogate can help prioritize numerical checks without measurably improving parameter recovery. This distinction is important in a single-cell inverse problem with weakly constrained parameters.

### Question and method

We studied the same decision in controlled Lotka–Volterra dynamics, a forced heat equation, Hodgkin–Huxley and a multicompartment HNN layer 5 pyramidal neuron. Given a nearby center, a numerical sensitivity matrix for one observed step and five candidate drives, choose one further measurement. Each simulator provided 512 training profiles with two matched perturbations per profile. Six networks received 600 updates for each of three seeds. We held out 16 calibration, 24 in-range and 16 shifted local draws per system. See [splits](splits.csv), [checkpoints](checkpoints.csv), [specification](PLAN.md) and [evaluation](evaluate.py).

We computed the projected increase in log determinant of precision along the weakest half of the initial numerical directions. Candidate central differences from three neural predictors supplied a mean score and sample standard deviation. A calibration quantile scaled this spread. We checked candidates in descending upper-bound order, stopping after at most two numerical sensitivities. All methods received the same local numerical update for recovery. The [proof](THEORY.md) gives a conditional bound on projected regret. This is a decision about one extra measurement given a good initial center. It is easier than fitting an unknown neuron from scratch.

### Waveform fidelity and decision fidelity

In the [unweighted mean across seeds](seed_means.csv), the secant-supervised FNO had the smallest in-range RMSE in all four systems. It minimized mean projected regret in two. The GRU ranked first by regret for heat and Hodgkin–Huxley. The heat differences were tiny. For Hodgkin–Huxley the GRU had 9.68 mV RMSE and 1.00 regret, versus 6.74 mV and 1.34 for secant FNO. A rank reversal does not show a universal conflict. See [rank counts](ranking.csv).

In HNN the secant FNO averaged 2.54 mV, centered relative error 0.174 and spike F1 0.997 at both ±1 and ±0.5 ms. Plain FNO averaged 2.87 mV but a slightly lower centered error of 0.168. The [three-member secant ensemble](ensemble.csv) reached 2.29 mV, 0.138 and 0.998 at both tolerances. Its relative Jacobian error was still 0.725. Calibration covered the whole voltage prediction on 23 of 24 in-range profiles and just 8 of 16 shifted profiles. The simultaneous voltage radius was 33.76 mV, too wide for precise reliability claims. This is a different protocol and training budget from prior GRU studies.

### What verification bought

On the 24 HNN profiles, [calibrated secant ranking](decisions.csv) reduced mean projected regret from 0.02278 with two random checks to 0.00048. The [paired difference](paired.csv) was −0.02230 with a descriptive 95% interval [−0.05269, −0.00354]. Both used two checks or 40 additional numerical solves. The learned method also incurred inference and training cost. Even uncalibrated upper ranking had comparable regret. The calibrated rule never stopped early in this cohort. Its mean certificate of 2.98 greatly exceeded observed regret.

The normalized parameter MAE difference was −0.00022 [−0.00084, +0.00038]. We cannot assert better recovery. [Test-time refinement](adapt-hnn-diff.csv) gave exactly zero mean change in HNN recovery and regret. [Local optimizer controls](opt-hnn-diff.csv) gave virtually identical results for analytical ridge and L-BFGS-B in range. This comparison on a quadratic approximation provides no evidence of a faster nonlinear optimizer.

### Failure cases and recordings

Changing the integration output interval to 0.125 ms raised mean single-seed HNN secant RMSE to 4.11 mV on a four-profile probe. Extending the repeated stimulus to 1,024 ms produced 333.20 mV RMSE. The clock extrapolates far beyond its training support. This architecture cannot be used for such rollouts. The [separate frozen FNO stress test](stress_diff.csv) increased error by 28.99 mV on the basket template and by 25.50 mV for an unobserved −60 mV initialization, relative to default initialization. Only the first three gains were shared across templates. The unconstrained linearized inverse can leave physical ranges under misspecification.

On [12 independent mouse donors](sources.json), a separate polynomial response model used three sweeps and predicted two held-out sweeps per donor. [Adaptive weak selection](allen.csv) averaged 7.12 mV and 0.698 centered relative error, against 7.88 mV and 0.809 for random and 6.90 mV and 0.668 for fixed. The [adaptive minus random interval](allen_diff.csv) was −2.17 to +0.64 mV. Adaptation tied unweighted weak design and spike F1 was zero wherever defined at both tolerances. This retrospective null provides no validation of a biological fitting advantage.

### Scope of comparisons

The [report script](report.py) produced 6,528 evaluation rows including seed averages at the prediction level, 31,904 decision rows, 3,968 paired contrasts, 108 rank summaries of 15 pairs each, 72 shift AUROCs and 3,456 risk summaries. The additional contrasts are 20 for Allen, 40 local optimizer, 16 test-time adaptation and 10 stress. Outcomes share draws and are strongly dependent. No multiplicity correction or confirmatory interpretation. The separate sensitivity audit counts each cutoff, scaling and protocol explicitly. Computational accounting and published policy comparisons are in the [methods notes](README.md).

### Where the fitted parameters were wrong

The [sensitivity audit](audit.py) covers [1,752 distinct Jacobian files](checks.txt), equivalent to 360,360 five-protocol component traces counting individual protocols separately. They include repeated stencils and controls, not 360,360 independent neurons. The [archive comparison](replay.csv) agrees to within 2.5 × 10⁻¹¹ mV for archived true and recovered waveforms. The archive supplied only summary sensitivities for the default, which matched exactly. The [complete tables](weak/) contain 24,960 descriptive rows across cutoffs, including mathematically equivalent gain and unit-box scalings.

In the [weakest half](half.csv) of the 20-dimensional gain space, the archived hybrid's pooled error share was 98.76% at the default, 99.28% at truth (95% profile bootstrap 98.49–99.81%), and 99.34% at the recovered estimate. At truth, using the other three measurement amplitudes yielded 97.92%. The two finite differences and two integration resolutions gave 99.24–99.39% on fitting stimuli. CMA-ES and ABC refinement also concentrated error there (98.58% and 98.22% at truth). The corresponding hybrid permutation and coordinate-second-moment Gaussian controls were 50.25% and 81.91%. The stronger null matters. In dimensional physical units even the matched null reached 99.91%.

At the base step and true profiles the 10- and 30-parameter hybrid shares were 99.99% and 68.96%. On 16 fresh 20-parameter profiles the local ridge estimate produced just 44.29% without noise and 42.10% with 1 mV noise. Both the estimator and the profiles changed, so this cannot isolate their separate effects. The [full-range perturbations](weak/ranges30.csv) found three coordinates below the 10⁻⁵ mV activity threshold at default, indices 5, 15 and 25 (calcium-activated potassium conductance in the three compartments). This is local practical insensitivity. It does not establish structural non-identifiability.

**Conclusion.** These simulations support a conditional concentration of fitting error and improved local acquisition scores in one bounded design task. They leave reliable recovery, cross-template inference and a computational advantage over numerical experiment selection unresolved. The [independent numerical check](check_complete.py) recomputed the HNN ensemble metrics and calibrated regret using saved arrays and a second singular-value formula.
