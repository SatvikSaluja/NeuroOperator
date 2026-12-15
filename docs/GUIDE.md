# From a cortical circuit to an inverse problem

## 1. What the machine sees

Imagine a population of branching neurons receiving input near their cell bodies and another input farther along their dendrites. Currents flow through the branches. HNN computes a signed measure of current times separation along the cortical axis. Add the superficial and deep signals to obtain a single dipole trace. Two large opposite currents can leave a small sum. A dipole is one modeled source of an electromagnetic measurement. No scalp or head model appears in this experiment.

The simulator knows exactly what we changed. Turn knob **a** and incoming proximal AMPA connections change strength. Turn **b** and one pathway of deep inhibition changes strength. Both knobs equal one at the example values. An experimenter gets a trace and a schedule. A modeler also knows the knobs during training. During inference those settings become the unknowns.

Start by opening figures/ambiguity.png. One curve came from settings (1.15, .75), the other from (1.25, 1.05). Follow both through the large deflections. The difference is visible, but sparse samples and noise can hide it. This example was chosen by searching the bank. Average performance needs a separate test.

## 2. Why repeating a trial matters

A nominal input centered at 26 ms gives each driven cell a jittered event. The nominal Gaussian is a description of timing. The exact events affect whether and when cells fire and recruit others. A small change can change which wave dominates. If you predict tomorrow's trial using only the schedule, you have to average over possibilities. Squared error favors that average. Averaging sharp events at different times can wash out every sharp peak.

Read data/id_0.npz and data/seed_0.npz with NumPy. The first four entries of params coincide. Seed differs. In each file y has two rows and 321 columns. Sum the rows and take every fourth column up to but excluding column 320 to match the 80 training points. The eight-repeat analysis asks how variable a single trial is at each instant. The fixed control asks what would change if all runs shared the same event offsets. They answer different questions.

## 3. Why call it an operator?

A scalar function can turn a number into a number. Here the input includes two entire curves and the output consists of two new curves. A computer needs samples. A conventional MLP treats each sensor and output time as a different coordinate. Querying an intermediate time requires interpolation.

DeepONet makes a list of coefficients from sensors. A second network produces a list of basis values for any requested time. Multiply corresponding entries and add. Each layer gets its own coefficients. PCA regression instead learns fixed output patterns by decomposing training traces, then predicts their amplitudes linearly.

The Fourier model describes hidden channels as waves. At each retained frequency it learns how much of one channel to mix into another, including phase. The inverse transform converts the mixture back to time. Adding a local path preserves access to sharp variations, and a nonlinear activation lets patterns interact. The frequency index refers to cycles across the full window, so the same weights can operate on 80 or 160 samples. A time-domain filter with 11 taps covers a shorter duration at twice the sampling rate. These distinctions make the fine-grid test meaningful even though the underlying simulation never changes.

## 4. Reading a result without fooling yourself

Suppose the true two-sample trace is [1,0] and the prediction is [0,1]. The two have identical peak magnitude, but the peak moves one step. Relative error is the length of [-1,1] divided by the length of [1,0], or about 1.414. Zero prediction gives one. Smaller is better. When two peaks nearly tie, even a tiny error can change the peak location. Look at fixed case 8 in figures/traces.png.

Run comparison at the same held-out cases. Subtract errors case by case before sampling cases with replacement. The resulting spread shows whether a contrast depends on a handful of conditions. Three fits vary initialization. Neither this nor case resampling captures uncertainty about choosing a different biological model.

## 5. Confidence and ambiguity

For each calibration trial find the single worst absolute error over time. Sort 48 such numbers. To target 90% coverage use rank 45, because 49 times .9 rounds up to 45. Add and subtract this value around every predicted time. Ask how many new traces fit inside for their entire duration. A wide band can pass while saying little. Check width against typical peaks and see whether the three trained models disagree on bad cases. Agreement can also mean they learned the same misleading average.

For inversion, draw an eight by eight board of candidate settings. For each square compute squared mismatch only at the observed times. If the assumed noise SD is one unit, a mismatch of two units at one sample multiplies likelihood by exp(-2), about .135. Multiply across readings, then normalize all squares to sum to one. The code uses a stable softmax to avoid numerical underflow. The brightest square is MAP. A weighted center gives the posterior mean and can fall between plausible solutions. A low-entropy board concentrates on few squares. A wrong simulator can produce a very confident wrong answer.

## 6. How to extend the work

Inspect out/posterior.npz. For gridhnnposterior, row 0 corresponds to the first candidate truth and first noise realization. Reshape its 64 entries into eight rows for excitation and eight columns for inhibition. Compare gridfnoposterior at the same row. Then check off-grid performance in out/inverse.csv. The discrete library has a built-in advantage when truth is one of its entries.

A useful next experiment would log exact drive-cell events and compare models given schedules, realized events, or only noisy onset estimates. Hold parameter settings constant across those views. Fit a stochastic residual model only after collecting repeated trials per training setting. Calibrate on entirely new settings and evaluate new event seeds. Finally vary mesh and inhibition pathways. Without that progression the present results cannot tell us which synapses a human brain actually uses.

For the equations and experimental details continue to METHODS.md. For the evidence behind the architecture choices read REVIEW.md. For decisions and numerical results read REPORT.md.
