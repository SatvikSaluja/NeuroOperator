# Can pair-trained cells compose into sparse random networks?

**Yes, within the tested coupling range.** On 128 new random 16-cell circuits, the frozen 9,216-update GRUs achieved mean voltage RMSE of 5.72 mV and spike F1 of .961. With the same inputs and an independently drawn incorrect graph, RMSE rose to 12.97 mV. Increasing the conductance of every sparse edge fourfold raised error to 11.25 mV even with the correct graph.

[Prospective design](plan.md) · [Estimates](summary.csv) · [Paired intervals](paired.csv) · [Schedules](cases.csv) · [Seed results](seed.csv) · [Graphs](graphs.csv)

![Connectivity transfer and controls](wiring.png)

## What was held out?

Training used isolated layer 2 pyramidal and basket cells and incoming events recorded from reciprocal E–I pairs. The earlier evaluation used alternating rings. Neither training nor fine-tuning used random networks. Checkpoints were frozen before this test. All 2,048 test cell parameter vectors differ from the training, initial validation and two extended-training test cohorts. Cell templates, parameter ranges, four-bin delay, temperature and stimulus families stayed fixed.

Each schedule uses the same 16 cells, gains and exogenous inputs in four reference simulations. Ring targets receive one opposite-type edge from their predecessor. Rewired targets choose one random opposite-type source independently. Sparse targets choose two distinct excitatory and two distinct inhibitory sources, without self-loops. Same-type connections are new. The 128 sparse adjacency matrices are distinct and 110 are strongly connected. No draws were discarded. The full condition uses the same sparse adjacency matrices. Each random graph accompanies one independent schedule. Graph and schedule variation therefore cannot be estimated separately.

For scaled sparse wiring, E and I edges carry 0.007/4 and 0.022/4 nominal conductance, respectively, before cell-specific gain multipliers. Every target receives 0.0145 in total, the **network average** for the ring. This does not match each ring cell’s input, excitation/inhibition balance or realized synaptic activity. The full condition restores the nominal per-edge weights, quadrupling the total. Delays are four 0.5 ms bins from bin start. These are sampled somatic E/I circuits constructed from HNN-Core templates with NEURON, not a full cortical column.

## Frozen-model comparison

The numerical reference routes threshold crossings using the specified graph. The learned GRUs maintain their own states and exchange only their own predicted spikes over that graph. Voltage RMSE is averaged over traces and then seeds. Spike F1 uses one-to-one upward zero crossing matches within ±1 ms. Each entry below uses identical schedules across conditions.

| Wiring | 2,304 updates, mV / F1 | 9,216 updates, mV / F1 |
|---|---:|---:|
| Ring | 7.69 / .927 | 5.74 / .957 |
| Rewired, one incoming edge | 7.90 / .919 | 5.95 / .950 |
| Sparse, scaled | 7.33 / .940 | 5.72 / .961 |
| Sparse, full | 13.05 / .813 | 11.25 / .850 |

The primary test supplies an independent incorrect adjacency matrix with identical incoming counts by type, nominal weights and delays, scoring predictions against the correct sparse reference. Correct minus incorrect RMSE was **−7.25 mV** (95% paired interval −7.55 to −6.96). All 128 cases favored the correct graph for each seed. Ignoring all connections gave 12.62 mV. This tests the value of known wiring for forward simulation. No graph was inferred from measurements.

| Seed | Scaled sparse RMSE (mV) | F1 |
|---|---:|---:|
| 11 | 5.737 | .959 |
| 29 | 5.642 | .964 |
| 67 | 5.783 | .961 |

Secondary comparisons use the same 10,000 schedule bootstrap draws, conditional on the fitted models. The scaled sparse minus ring difference was −0.017 mV (−0.355 to +0.326). This does not prove equivalence. Full minus scaled was +5.53 mV (+4.79 to +6.26). [Population-level norm ratios](population.csv) averaged across the two cell types and three seeds were .116 for scaled and .213 for full. Using per-trace centered reference denominators, they were .295 and .555. The error numerator retains voltage offsets.

## Failure analysis

Supplying true incoming events to the same learned cells reduced scaled sparse RMSE from 5.72 to 4.80 mV and full-strength RMSE from 11.25 to 5.10 mV. This nondeployable diagnostic implicates feedback discrepancies under stronger coupling. It does not isolate a single biophysical mechanism. The predicted change from ring to scaled sparse wiring recovered 94.3% of the reference RMS magnitude, yet the relative L2 error of that change was .482. With full weights the values were 96.6% and .610. Matching the size of a perturbation does not ensure its time course is correct. [Response differences](effects.csv)

## Reproduction

Run `bash phase6/wiring.sh` after generating the long-v1 and long-v2 checkpoints. All 512 numerical trajectories passed exact independent event-list replay. The new graph implementations were checked against the original ring implementations. Each online forecast was replayed with the predicted incoming events, requiring identical spike bins and agreement within 0.000001 mV. The audit recomputes the primary contrast and hashes references, forecasts and model files. [Manifest](cache.sha256) · [Per-seed primary results](primary_seed.csv)

## Why the earlier ring audit gave 7.93 mV

The [earlier audit](../long-v1/README.md) used 2,304 updates on 256 schedules. The 5.74 mV ring control here uses 9,216 updates on 128 different schedules. On these same 128 schedules the 2,304 checkpoint scored 7.69 mV. The within-cohort improvement is 1.96 mV. The initial 7.93 to 7.69 difference is between samples. The separate [256-schedule continuation](../long-v2/paired.csv) gave 7.86 to 5.94 mV with those checkpoints.

The quarter-weight rule was specified in the [plan](plan.md) before data generation (commit 1fed3fa). Four edges replace one and both source types are balanced, so dividing by four keeps summed nominal graph conductance at 0.232. Cell gains and incoming event rates can still change the realized drive.

### Independent no-coupling and offset audit

We reran the same GRUs on identical external stimuli and gain vectors with recurrent input disabled. Targets remain coupled. Recomputed disconnected predictions matched the saved baseline within 0.000001 mV. For each seed, pooled relative error divides the residual norm by the reference norm. Rest-relative subtracts the common initialization of −65 mV from both traces. Centered relative instead removes each trace's own temporal mean from both prediction and reference before forming the ratio. The latter removes constant prediction bias and differs from merely centering the denominator. Ratios below pool all cells before averaging the three seed results.

| Graph | Online / disconnected RMSE (mV) | Online centered RMSE | Rest-relative | Centered relative, online / disconnected |
|---|---:|---:|---:|---:|
| Ring | 5.74 / 16.96 | 5.72 | .291 | .304 / .777 |
| Rewired | 5.95 / 16.94 | 5.92 | .308 | .321 / .777 |
| Sparse scaled | 5.72 / 12.62 | 5.70 | .279 | .291 / .585 |
| Sparse full | 11.25 / 22.42 | 11.19 | .524 | .546 / .965 |

[Raw offset audit](offsets.csv). Run `source env.sh && "$ML" phase6/offsets.py phase6/wiring.json` after the wiring study.
