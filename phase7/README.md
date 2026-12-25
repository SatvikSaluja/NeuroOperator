# Phase 7 · transfer and failure tests

[Design and amendments](../docs/plans/phase7/PLAN.md) · [Fault map](../FAULTS.md) · [Cell inventory](cells.csv) · [Sources and SHA-256](sources.json)

## Replay

On Linux x86-64 use the root installation (`bash install.sh`, Python 3.12, C/C++ tools) plus curl, unzip and flock. From the repository root run

```bash
bash phase7/run.sh
```

The script verifies [frozen inputs](inputs.sha256), downloads hash-checked NWB files from Allen, retrains Phase 7 models and compares regenerated CSVs with the archive. Allow roughly 2 GB of free space. Exact equality is environment-sensitive. The original CPU run used PyTorch 2.11.0+cu130, h5py 3.16.0, NumPy 2.4.4 and SciPy 1.17.1. The root installer uses CPU PyTorch. For external environments set SIM and ML to Python executable paths and optionally H5PY_PATH to a directory containing h5py. A parallel invocation exits with code 75. Create phase7/STOP to stop between stages. Resume with the same command after removing that marker. Results go under phase7/cache/repro, with per-stage timeouts and atomic per-case and 50-update checkpoints. Summary calculations repeat on restart. Use a separate empty cache for a fresh fit.

The [input builder](bundle.py) bundles synthetic reference arrays and frozen weights from Phase 6 only. Stimulation replay and checkpoint evaluation are included. Recreating the historical training campaigns is outside this rerun. Raw human files are never bundled. The analysis uses the locked manifest on replay rather than selecting a new cohort from a changing API. Initial replay attempts exposed a virtual-environment path issue and a missing initialization checkpoint. The runner preserves the interpreter symlink and includes those weights.

## Outside data

Both Allen and DANDI endpoints responded on December 23, 2026. We used the [Allen Cell Types Database](https://allensdk.readthedocs.io/en/latest/cell_types.html) alone. [Acquisition](fetch.py) selected one spiny L2 or L3 human cell per donor in ascending specimen order excluding the previous donor. The first eight donors contributed 212 long squares for fitting, the next eight 229 for testing. This chronological-ID design can confound transfer with collection differences. It does not establish human population performance. No mouse or DANDI cohort was evaluated.

All 16 records are NWB-1.0.5. The [extractor](extract.py) uses SI-valued arrays checked against step amplitudes, consistent with the version-dependent [AllenSDK reader](https://allensdk.readthedocs.io/en/latest/_modules/allensdk/core/nwb_data_set.html). It requires one continuous second at the specified current. Each voltage trace covers 8 ms of baseline and 56 ms after onset at 0.5 ms resolution. Only injected step change is supplied. Resting voltage, donor and morphology are hidden. This measures onset firing, not steady-state f-I. Absolute voltage depends on both model and recording offsets.

![Early firing rate by step and held-out cell](onsets.png)

The [frozen GRU](nofit-ci.csv) predicted 145 spikes across 229 sweeps versus 38 recorded, with no matches even within ±2 ms. On the 27 sweeps where both fired, mean absolute first latency error averaged across the seven contributing cells was 35.84 ms. [Sweep detail](nofit-curves.csv). Noise protocols existed for 13 of 16 donors. In the secondary [noise check](noise-ci.csv), all 39 test windows from six donors were silent in the sampled reference. No spike-timing inference follows. Noise pA denotes mean current over the post-onset segment.

The initial [426-step run](https://github.com/SatvikSaluja/NeuroOperator/tree/fe80e37/phase7) skipped 15 valid 50 pA steps because the short test pulse had the same amplitude. We restored all steps, refit from the original initialization and kept the split, budget and metrics fixed. These donors were already scored. The corrected analysis is not a fresh external replication.

## Metrics and controls

[Real-cell evaluation](real.py) compares frozen and adapted L2 excitatory GRUs, an identical scratch GRU, logistic history GLM with voltage readout and LIF. Both learned GRUs receive 300 Adam updates per seed. Fine-tuning always starts at simulation seed 11. Seeds vary minibatches, and for scratch also initial weights. No early stopping. The LIF uses a fit-only resting estimate and fixed constants. GLM histories are teacher-forced during fitting and generated at evaluation. Its spikes come from the Bernoulli process. The linear voltage head is scored independently.

For residual e = prediction − reference and centering operator C, [scoring](common.py) averages ||e||₂/√T and ||Ce||₂/||Cy||₂ per trace. Raw relative and centered RMSE are also saved. Constant targets have undefined centered ratios. Each donor has equal weight in A. Crossings are sampled upward transitions through 0 mV, without sub-bin interpolation. Match once within inclusive ±0.5/1/2 ms over the post-onset segment. Both silent means undefined, never perfect. Spike-count error is mean absolute error per sweep. First latency error excludes sweeps where either side was silent. [Confidence intervals](fitted-ci.csv) resample whole cells, 10,000 times, averaging seeds within cells and pairing common finite cells. They do not capture uncertainty in the fitting cohort. [Per-seed outcomes](fitted.csv) and [per-sweep counts](fitted-curves.csv) include failures.

The [detector](screen.py) uses no reference at inference. [Subgroup results](subgroups.csv) pool individual human sweeps for alarm counts, so RMSE there differs from the equal-donor estimate. Where three seeds are available, reported failures use seed-average RMSE. The descriptive 10 mV cutoff need not have clinical significance. The separately scaled dipole screen uses a distinct validation threshold.

## Human onset results

Voltage entries are donor means with 95% bootstrap intervals. Spike F1 columns use ±0.5, 1 and 2 ms, respectively. Count error is spikes per sweep.

| Model | RMSE (mV) | Centered relative | Spike F1 | Count error |
|---|---:|---:|---:|---:|
| Frozen | 15.49 [14.25, 16.54] | 2.911 [2.251, 3.647] | 0 / 0 / 0 | .538 |
| Fine-tuned | 4.60 [3.41, 5.94] | .841 [.632, 1.123] | 0 / 0 / 0 | .191 |
| Scratch | 4.50 [3.24, 5.94] | .717 [.518, .989] | 0 / 0 / 0 | .191 |
| GLM | 5.85 [4.69, 7.05] | 1.197 [.914, 1.589] | .013 / .020 / .032 | .377 |
| LIF | 13.42 [11.49, 14.77] | 2.270 [1.545, 3.075] | .012 / .024 / .064 | 2.463 |

Fine-tuned minus scratch was +0.102 mV [−0.023, +0.223] and +.124 [.105, .142] centered relative. The preregistered pretraining criterion failed. Every fitted GRU seed predicted zero spikes against 38 observed. The apparently low count error is what a silent predictor achieves on these windows. Seven cells contributed to fitted GRU F1. First-spike latency is undefined for both fitted GRUs. These observations are consistent with waveform MSE favoring a smooth conditional mean when spikes are rare or poorly aligned. No loss-function intervention was conducted on human data.

On the secondary noise windows, fine-tuned minus scratch was −0.040 mV [−0.178, +0.081] and −.009 [−.031, +.010] centered relative. Both stayed silent. [All noise sweeps](noise-curves.csv). The small sample and absence of observed spikes prevent a spike-transfer conclusion.

### Scope and history

The outside-data experiment uses the Phase 6 GRU component surrogate. No FNO, DeepONet or graph architecture was fine-tuned on human traces. Results concern these particular checkpoints and fitting budgets. The exploratory calcium test used new configurations, with lengths randomized independently of conductance gains. It addressed a specific channel hypothesis after seeing the first pattern analysis.

[Initial protocol](https://github.com/SatvikSaluja/NeuroOperator/commit/9eefe58) · [B interventions](https://github.com/SatvikSaluja/NeuroOperator/commit/7160389) · [Calcium test](https://github.com/SatvikSaluja/NeuroOperator/commit/e0230d9) · [Noise test](https://github.com/SatvikSaluja/NeuroOperator/commit/805e5af) · [Plateau correction](https://github.com/SatvikSaluja/NeuroOperator/commit/4c0266e)

On December 23 the isolated replay matched all 22 CSV files and the cutoff byte for byte ([verified hashes](verified.sha256)). It used the same host, cached downloads and resumable synthetic intermediates. Human GRUs were refit from the locked initializations into separate checkpoint files in the replay directory. This verifies computational repeatability on this machine, not independent biological replication.
