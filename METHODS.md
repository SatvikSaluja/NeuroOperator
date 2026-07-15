# Mathematical specification and experiment registry

## From events to a supervised map

For a fixed circuit, let $x$ include compartment voltages and channel states. Schematically each compartment satisfies $C_i\dot V_i=-I_{ion,i}-I_{syn,i}+\sum_j g_{ij}(V_j-V_i)$. Synaptic currents depend on presynaptic events, delays, conductances and reversal potentials. HNN integrates this coupled system and sums oriented intracellular current contributions into a dipole. The measured output here is the HNN layer result in nA m. Opposite layer contributions can cancel. The aggregate is exactly $y_2+y_5$, so it supplies no third independent training target.

For $t\in[0,80)$ ms, define a nominal drive $u_j(t)=\sum_k\exp[-(t-\mu_{jk})^2/(2\sigma_j^2)]$. The pair of envelopes belongs to $L^2([0,80])^2$. This is a restricted input family. HNN actually samples one event per drive cell per drive, with cell-specific jitter. The supplied curves encode nominal timing and multiplicity, not actual synaptic currents. Parameters $a,b$ multiply proximal AMPA weights and L5 basket to L5 pyramidal GABA-A weights respectively. Define $S(\theta,u,\epsilon)$ by simulation with those nominal schedules, topology fixed and seed-dependent event draws $\epsilon$.

Let $m=E[S\mid\theta,u]$. Expanding $\|S-G\|^2$ around $m$ eliminates the conditional cross term. The expected squared loss equals $E\|S-m\|^2+E\|m-G\|^2$. Thus a deterministic model predicting a single trial from nominal schedules has an irreducible squared loss. At each ID case, sample variance across eight trials estimates the first term for aggregate observations. Divide its time and case mean by mean squared signal to describe its scale. This decomposition does not hold for the mean of relative norms. The common-seed experiment targets a different conditional map $S(\cdot,\cdot,99999)$.

## Perturbations and sample allocation

The proximal vector in cell order L2 basket, L2 pyramidal, L5 pyramidal, L5 basket is $(.08831,.01525,.00865,.19934)a$ in HNN's weight convention. Delays are 0.1, 0.1, 1 and 1 ms. The distal AMPA vector for the first three groups is $(.006562,.000007,.1423)$, NMDA $(.019482,.004317,.080074)$ with 0.1 ms delays. Jitter SDs 2.47 and 3.85 ms follow the hand-tuned example. Unlike that example use cell-specific drive cells, a shortened window, earlier distal drive and 3 by 3 mesh. Recurrent inhibition is $.025b$. Other recurrent connections including GABA-B remain at Jones defaults. The ±40% range is an engineering sensitivity neighborhood, without a claim to human population plausibility.

|Purpose|Cases|Rule|
|---|---:|---|
|Pilot|4|Baseline, each gain lowered separately, exact repeat|
|Train, validation, calibration, ID|256, 40, 48, 48|Separate randomized Latin hypercubes over gains [.6,1.4], proximal [22,30], distal [47,57] ms|
|Later, double, extrapolation|32 each|Shift proximal onset by 13 ms, add a second proximal pulse 8 ms later, or add .8 to a|
|Repeat seeds|48 plus 288|Same ID conditions, seven additional realizations. Analyze as 48 groups|
|Common randomness|392|Train, validation, ID, calibration with the same respective covariates as above using one fixed event seed|
|Inverse grid|128|Both distal timings at all 64 gain pairs, proximal 26 ms|
|Off-grid|64|32 independent joint settings Latin hypercube in [.65,1.35] squared at both timings|
|Replay|32|Fresh simulations at estimates obtained by gradient optimization|

HNN dt .025 ms. Assert finite layers and additivity before retaining every tenth value including 80 ms. Training uses indices 0,4,...316 of the saved trace. Fine evaluation uses 0,2,...318. No smoothing or anti-alias filtering, so frequencies are descriptive DFT bins of the sampled trace. No claim about continuous spectra or changing the solver time step. Input features are evaluated anew at the requested grid. The thin slice of functions and lack of a separate corner holdout limit transfer claims.

## Model classes and controls

Minimize mean $(G_c-y_c)^2/s_c^2$ over examples, layers and times, with $s_c$ the layer RMS of training samples. AdamW at .004, default weight decay .01, batches 32, gradient norm capped at 1, 45 epochs. Checkpoint at minimum validation loss per run. Seeds 11, 29, 67. Primary comparisons use the mean prediction. Select the uncertainty ensemble by minimum validation ensemble aggregate relative error, including diagnostic ablations. Report full FNO separately. There is no test-driven choice of training epoch. See PLAN for prospective gates, with diagnostic controls added after the first fit.

* The constant is the training mean curve. Center sensors and outputs for ridge and solve $(X^TX+\lambda I)B=X^TY$ for positive $\lambda$ selected from .01 through 100 by factors of ten on validation MSE. Project targets onto the first eight training right singular vectors for PCA ridge. The MLP maps 160 drive sensors plus two gains through two width 96 GELU layers to both traces.
* DeepONet computes $G_c(t)=\sum_{j=1}^{32}B_{cj}(u,\theta)T_j(t)$. Same branch hidden widths, coordinate trunk with time and eight sine/cosine pairs, width 64. Fine branch sensors remain fixed. Ridge and MLP use linear interpolation with endpoint hold.
* Lift drive, centered scaled gains and time to 20 channels. FNO applies three $v\mapsto\mathrm{GELU}(Wv+b+\mathcal F^{-1}(R_k\hat v_k))$ blocks with complex matrices for bins 0 through 15 and zero elsewhere. Real transform discards imaginary DC. Read out two layers linearly. The FFT implies periodic extension, and all models can see future scheduled drives. This is offline response prediction. CNN replaces each block by an 11-tap convolution. Its receptive field in ms shrinks at the fine grid.
* FiLM uses only time and drives in the lift, with gain-dependent affine scaling and translation before each activation shared over blocks. Small changes depth and width together to 2 and 12. Low keeps four modes. Half uses the first 128 cases and fewer updates. Blind zeros the two gains, keeping the same architecture. Equal epochs do not imply equal FLOPs or full hyperparameter optimization.

## Uncertainty, statistics and inverse tests

Relative error is $\|\hat y-y\|_2/\|y\|_2$. NRMSE uses the centered truth norm instead. All summary scores are case means. Peak is the maximum absolute value and latency uses its first index. Power error is the absolute relative difference of summed squared non-DC rFFT magnitudes (Nyquist included once), frequency is absolute argmax bin difference times 12.5 Hz. Coupling is absolute error of within-trace layer correlation. Neither peak nor coupling identifies spikes. Report descriptive percentile intervals from 2,000 bootstrap resamples of cases, paired for differences and averaging noise draws within truth first. These approximate case uncertainty conditional on trained weights and this design. Latin hypercube dependence, multiple contrasts and a single training design preclude interpreting these as confirmatory repeated-study intervals.

For calibration residual $r_i=\max_t |y_i(t)-\bar G_i(t)|$, take the $\lceil(n+1)(1-\alpha)\rceil$ order statistic with infinity appended. The band adds and subtracts this radius at every aggregate sample. Standard rank arguments require exchangeability. Stratified splits and shifts warrant empirical interpretation. Use the L2 norm of the pointwise population SD across members for pre-outcome sorting. This measures fitting disagreement only.

For observation operator $H$ and fixed seed, let $z=HS(\theta,u,99999)+\eta$, $\eta\sim N(0,\sigma^2 I)$. Measurements are model outputs with artificial noise. Under a uniform grid prior on all pairs from .65 through 1.35 by .1,
$$p_i=\mathrm{softmax}_i[-\|z-HF_i\|^2/(2\sigma^2)].$$
Here $F$ is HNN or a substitute bank. At noise SD .001 and .003 nA m use 16 draws per truth, shared across methods. The same indexed draws couple comparable masks. The posterior mean minimizes squared parameter loss. Report its MAE per gain averaged across gains plus MAP error and replay. The prior MAP tie is arbitrary. Random8 restricts the bank to eight uniformly sampled candidates without replacement. The 90% set includes sorted states through first cumulative mass ≥ .9. Off-grid truth has zero prior mass so set coverage is omitted. Entropy $-\sum p_i\log p_i$ is in nats. On grid, subtract mean entropy from $\log64$ to estimate expected information under the matched model. Surrogate error and missing jitter are absent from the assumed likelihood, an intentional misspecification test.

Single observes 20 through 72 ms by 4, second changes distal mean from 52 to 32 ms, early stops before 48 ms. Layers stacks both channels, both stacks protocols, dense samples the original protocol every 2 ms through 74. The latter three have 28 readings with the same per-reading noise. This equalizes count only. Layer measurements are idealized and their independent noise does not sum to the assumed aggregate noise. Optimize continuous gains through the full FNO with projected Adam, 100 steps at .025, three diagonal starts .7, 1, 1.3, retaining lowest observed scaled squared residual. Re-evaluate at its fitted gains using HNN. No global convergence guarantee.

Structural identification would require injectivity for the whole admissible domain in the noiseless setting. Finite separation tests address practical ambiguity only. Sensitivity to varying one coordinate can coexist with confounding along a joint direction. Distinguish posterior concentration under a specified bank from its calibration under true HNN observations and from uncertainty about the validity of HNN itself.
