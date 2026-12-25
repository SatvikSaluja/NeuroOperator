# Phase 11 — temporal resolution and composition

All results here are exploratory. [Protocol and amendments](../docs/plans/phase11/PLAN.md). Validation only. The 29 held-out DANDI assets are outside this phase. Use bash phase11/resume.sh in the existing workspace after workers exit. It requires Phase 6 weights, Phase 10 caches, env.sh and the two original Python environments. Cache files and large checkpoints are local. Training snapshots have separate step, budget and seed fields. Do not compare a partial sweep to a completed baseline. Training scripts stop at the battery guard or calendar cutoff. An interrupted GPU-free run can be resumed. A missing snapshot in a data-size curve can occur when its simulation prefix was incomplete at that step.

## What the controls show

* [Grid scores](transfer.csv) from [independent solves](grid.py) and [evaluation](transfer.py). The phase 10 wide GRU maps samples to updates. Changing input bin duration changes the number of state updates per physical millisecond. Output interpolation alone cannot correct this. Compare corresponding 2 kHz outputs only. Morphology conditions scale one apical trunk in one template, not five independent biological cells.
* [Conversion control](resample.csv) and [paired intervals](resample_pairs.csv) from [resample.py](resample.py). Averaging current and accumulating events onto the training grid recovers most performance. Most inputs in this experiment originated on that grid. [Fresh 16 kHz stress cases](alias.csv) show greater timing sensitivity to event rounding than to averaging noise. See [generation](alias_sim.py), [scoring](alias_score.py).
* [Circuit scores](circuits.csv) and [paired intervals](circuit_pairs.csv) from [circuit_sim.py](circuit_sim.py) and [circuit.py](circuit.py). All three frozen seeds use their own predicted spikes. Suppression leaves the coupled reference unchanged. Bootstrap across 16 schedules after averaging seeds and cells. First local interval calculation reduced across cells before time. The corrected version checks equality with trace-level scores.
* [Timing](cost.csv) covers warmed CPU inference including input conversion vs sequential NEURON solve with voltage recording, excluding cell construction. Concurrent jobs and noncontemporaneous timings confound comparisons. Fit-only break-even excludes data generation. Solver has lower error. The C++ dipole solver has different targets. No GPU or matched-accuracy acceleration claim.
* [Recording metadata](units.csv) and [audit](audit.py). All 651 used windows reproduced. The replay checks consistency, not recording quality. An initial starting-time scalar conversion failed and was fixed before replay. The initial adaptation process failed on a missing import before fitting. [Adaptation](adaptation.csv) uses recorded rest and optionally a training-group current scale. Raw errors are trace averages. Paired differences in [pairs.csv](pairs.csv) use equal donor weights. Skips are recorded in cache when a draw has no qualifying spike. [Fitting](human.py), [summary](report.py).
* [Learning snapshots](learning.csv) from [train.py](train.py). Width and loss ablations share minibatches. Exponential and linear gates multiply the inferred rate by dt. These are learned updates, not an exact membrane model. Horizon models use a subset of prior training profiles. Full-sequence RMSE and centered relative error are means of trace metrics. F1 and F05 match upward zero crossings within ±1 and ±0.5 ms respectively. Window F1 treats each window independently. Intervals condition on observed seeds. No correction across exploratory model families.

## Timing information transfers across simulated cell types
 
![Voltage error and paired uncertainty across three simulated cortical cell types](timing.png)

[Plot script](figure.py) · [Vector PDF](timing.pdf)

For an event with weight w arriving a fraction f into a half-millisecond bin, split w between adjacent bins with weights (1−f)w and fw. This preserves total input and the weighted time of arrival. It requires the original timestamp. The cell model is frozen. This is a preprocessing result for externally scheduled drives. It does not establish resolution invariance of the GRU or causality for a recurrent circuit.

Across three seeds, each with 64 profiles, the following results compare bin-left rounding to fractional placement. The two L2 models share new profiles, separate from L5. The paired 97.5% intervals resample profiles after averaging across seeds. Relative error subtracts each trace's mean.

| Cell | RMSE mV | Improvement interval mV | Relative L2 | F1 ±1 ms | F1 ±0.5 ms |
|---|---|---|---|---|---|
| [L5 pyramidal](offset.csv) | 5.374 → 3.929 | [0.859–2.036](offset_pairs.csv) | .229 → .168 | .981 → .981 | .940 → .959 |
| [L2 pyramidal](type0-offset.csv) | 6.122 → 4.727 | [0.716–2.064](type0-offset_pairs.csv) | .239 → .183 | .970 → .970 | .945 → .960 |
| [L2 basket](type1-offset.csv) | 6.739 → 4.078 | [1.882–3.597](type1-offset_pairs.csv) | .304 → .184 | .965 → .978 | .954 → .973 |

Nearest-bin rounding intervals included zero in every type. Evaluating the feature kernel at exact event offsets yielded lower mean errors than fractional placement for L2, but missed the strict F1 gate in L5. Noise-only predictions were invariant across encodings. In an artificial equal mixture of true and snapped events the two reference traces have identical binned inputs. Their midpoint minimizes conditional squared error, giving RMS ambiguity of half the pooled RMS difference. The [L5 value](floor.csv) of 3.19 mV is specific to this constructed distribution. It is a different aggregation from mean per-trace RMSE.

[Simulator](alias_sim.py) · [Scorer](offset.py) · [Independent check](verify_offsets.py) · [72 recomputed model rows](recomputed.csv). Verification uses the saved predictions and freshly reads the cached reference arrays. It is not an independent retraining. No human transfer claim follows.

## Training library and recovery

[Manifest](library.csv) · [Independent verification](library_check.txt) · [Check script](verify_library.py). The 49,152 training traces share 4,096 profiles and four input families across three cell models. They are not 49,152 independent profiles. SHA256 and shape checks do not establish physiological validity. The archive keys point to phase10/cache/grid/{type}-{profile}.npz. Generate with [library.sh](library.sh). Run python3 phase11/progress.py to count completed snapshots. The [checkpoint audit](checkpoints.py) restores weights and Adam state and checks finite tensors and update numbers. [Status](checkpoints.csv) reflects the latest audit only. The 300-update scaling pilots have only traversed the early segment of a 7,200-update schedule. A fixed update count gives fewer passes per trace as data size grows.

## Battery checkpoint, 25 December

All five active trainers exited at the preregistered battery reserve. No unattended jobs remain. Reload verified 106 local model/optimizer states. The generation and transfer controls are complete. [Scaling](learning_means.csv) includes 39 early snapshots and 13 at 1800 updates, plus six early horizon snapshots and one at 1800. [Human adaptation](adaptation_means.csv) covers 61 of 90 fits. Counts vary by arm. Remaining work includes extended training, seeds 29 and 67 of the horizon pilot, remaining human fits, ensemble/distillation and the trained continuous-gate grid evaluation. Resume on AC with bash phase11/resume.sh before the cutoff. The launch script requires existing local caches. The current weights and recordings are not on GitHub. This checkpoint does not establish improved final-test accuracy.
