# Can learned cells predict the spikes they exchange?

Three observations matter for composition. The same model can improve its mean voltage error while missing more spikes. Known cell properties and a short pulse profile both help it generalize across synthetic cells. Even with exactly correct incoming events, a substantial voltage error remains.

## The trade-off near firing onset

[Prospective protocol](threshold-v2/plan.md) · [Paired estimates](threshold-v2/paired.csv) · [Cell results](threshold-v2/single.csv)

We added 384 step responses per cell type to the original 512 training cases. Random acquisition and threshold bisection used the same 32 configurations, 12 current queries each. Models never saw test thresholds. The 24 new GRU fits used 40 epochs, three seeds and about 494 summed training seconds. The original GRUs are historical controls with different training budgets. Each new arm used the same waveforms for both objectives. The auxiliary loss adds 0.35 times binary cross entropy on predicted voltage divided by 8 mV, with fivefold weight on positive bins (voltage ≥ 0). It rewards suprathreshold voltage rather than directly optimizing event matches.

| Training | Near onset RMSE (mV) | Spike F1 within 1 ms | Pair RMSE | Four-cell RMSE |
|---|---:|---:|---:|---:|
| Original | 13.23 | .003 | 13.13 | 13.73 |
| Random | 9.11 | .232 | 13.27 | 13.35 |
| Targeted | 7.30 | .159 | 12.87 | 13.05 |
| Random + spike loss | 14.05 | .227 | 13.47 | 13.82 |
| Targeted + spike loss | 8.20 | .405 | 13.02 | 12.95 |

On 64 fresh configurations at 98% and 102% of estimated onset, targeting under voltage loss reduced spike F1 by .073 (paired 97.5% interval −.142 to −.005). At 102%, all basket references fired but the targeted model never crossed zero. It learned to stay below threshold even as voltage RMSE improved. On 64 fresh pairs the corresponding RMSE change was −0.40 mV (−1.03 to +0.23). Both primary contrasts resample schedules, keeping seeds and cells together. These intervals condition on the fitted models.

The auxiliary loss helped targeted acquisition (+.246 F1, exploratory 95% interval .190 to .302). Basket firing at 102% rose to 29%, still far from 100%. Under random acquisition the same loss produced false spikes on 89% of below-threshold pyramidal trials. The targeted spike loss had no clear pair advantage over targeted voltage loss (+0.15 mV, −0.44 to +0.73).

![Per-seed transfer](threshold-v2/transfer.png)

### A simpler control for firing occurrence

[Independent protocol](onset-v1/plan.md) · [All comparisons](onset-v1/paired.csv)

For fixed 50 ms pulses, regress the midpoint of each training onset bracket on the two intrinsic gains, their squares and product, with an intercept. Classify a trial by comparing current with the fitted onset. This uses the sequential training design and known pulse family, with no test probes. The new currents were independent of the individual test thresholds. Across 256 paired configurations the quadratic rule missed two pyramidal and one basket spike-producing trials, with zero false positives. Linear regression made six errors. A constant threshold made 88. The targeted spike GRU averaged 60 errors over three seeds. The quadratic minus GRU error difference was −11.13 percentage points (95% paired interval −13.54 to −8.79). This restricted binary task cannot establish timing, arbitrary stimulus transfer or feedback accuracy.

## Unseen cell configurations

[Protocol](morph-v1/plan.md) · [Results](morph-v1/summary.csv) · [Additional comparisons](morph-v1/exploratory.csv)

We varied six physical factors on one L2 pyramidal template. Training, validation, test and geometry shift used 48, 12, 32 and 16 distinct identities with 16 stimuli each. A separate 12-pulse assay measured two hyperpolarizing responses, weak depolarization, onset, spike count and first crossing. Each of four GRUs used six conditioning channels, including zeros for the blind control. Twelve fits took about 297 summed training seconds.

| Conditioning | Test RMSE (mV) | Test F1 | Shift RMSE (mV) | Shift F1 |
|---|---:|---:|---:|---:|
| Blind | 17.30 | .653 | 19.74 | .549 |
| Physical factors | 11.21 | .899 | 14.29 | .801 |
| Pulse profile | 11.36 | .886 | 13.74 | .809 |
| Linear onset proxy from factors | 13.17 | .831 | 18.20 | .635 |

The profile improved all 32 test identities over blind prediction (mean −5.94 mV, paired 95% interval −6.86 to −5.05). Its difference from physical conditioning was +0.14 mV (−0.27 to +0.58). These results do not establish equivalence or transfer to biological donors. The cost of profiling matters if physical factors are available. On this CPU the mean assay cost was 254 ms, simulation 21.5 ms/query and warm GRU approximately 2 ms/query. Setup alone amortized in about 13 queries, using separately timed runs and excluding training.

![Identity-level errors](morph-v1/comparison.png)

## Feedback on independent rings

[Protocol](rings-v1/plan.md) · [Schedule results](rings-v1/ring_case.csv) · [Seed metrics](rings-v1/ring_seed.csv)

Original frozen GRUs trained on isolated cells were connected into directed alternating rings. The first cells share stimuli and parameters across sizes, but closing a different ring changes the incoming edge. The stress test jointly increased conductances by 50% and delay from four to eight bins. All 384 coupled references matched explicit event-list replays exactly. The separate 128 acquisition-study circuit replays also matched. Reference spikes enter the diagnostic only. Online inference updates its own state and synaptic inputs using predicted crossings.

![Feedback comparison](rings-v1/feedback.png)

For eight cells under standard coupling, online error was 12.14 mV, ignoring edges gave 16.59 and replaying reference events through learned cells gave 9.91. The paired online penalty was 2.23 mV (95% interval 1.82 to 2.65), rising to 2.87 (2.34 to 3.41) under joint stress. Exact events leave substantial cell-level approximation error. The penalty is a counterfactual difference in RMSE, not an additive variance component. Average error did not grow monotonically with ring size over 64 ms. Longer rollouts and dense recurrent topologies remain untested.

### CPU cost and reproduction

One warm call per schedule on a single thread with seed 11, including GRU input construction and feedback. The reference is our sampled Python/NEURON loop. Both exclude disk access and construction. In the repeat pass the measured solver / GRU means were 18.22 / 14.35 ms (2 cells), 27.04 / 15.81 ms (4) and 43.96 / 16.38 ms (8). The corresponding speed ratios were 1.27, 1.71 and 2.68. The first pass gave 1.19, 1.70 and 2.77 under concurrent training. These timings compare unequal accuracy and exclude training. They cannot establish speedup over an optimized NEURON network.

After environment setup run `bash phase6/round2.sh` at repository root. The three-hour cap includes regeneration of missing original training assets. Rerun to resume. Keep frozen configurations unchanged for existing caches. Data and checkpoints stay local. Manifest hashes include timings so they are specific to that run. Checkpoint rescoring tests reproducibility of evaluation, independently of the reference event replays. Neither check is a replication on biological recordings.
