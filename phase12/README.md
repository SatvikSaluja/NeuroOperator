# Phase 12 | Reproduction and scope

From a clone, install NumPy and SciPy for the offline replay. For a full baseline fit also install PyTorch. Reference environment was Linux x86-64, Python 3.12, NumPy 2.4.4, SciPy 1.17.1 and PyTorch 2.11.0+cu130 on one CPU thread. Activate the environment or set ML to its absolute Python path. Run from the project root.

```bash
bash phase12/rerun.sh --retrain
```

Omit `--retrain` to verify the final predictions and intervals and regenerate both canonical tables without fitting. The runner uses no external services. It compares byte-for-byte against the versioned CSV and Markdown. The full option also trains the seed 11 GRU60 baseline for 7,200 updates from random initialization in a new empty fitting directory using bundled synthetic training features. To resume an interrupted fit, set RETRAIN_DIR to the printed training directory.

[Clean-clone transcript](replay.txt) · [Weight and metric check](retrain.json) · [Retrainer](retrain.py) · [Array provenance](pack.py) · [Independent scorer](check_final.py)

The full run took 164.56 s excluding dependency installation and clone time at 08cdf59, in a fresh local Git clone excluding personal files. An initial invocation resolved the virtual environment symlink to a Python without SciPy. Retrying with the environment exposed a missing cache parent, now created by the retrainer. The rerun verified all tensors and all four metrics against archived seed 11. This check covers the shorter baseline. It does not retrain the 30k model, download human files, rerun HNN, or independently regenerate the historical studies. The final test was scored once. Replays use saved predictions, never test-driven model selection.

## Research scripts and inputs

* [Plan and amendments](PLAN.md) and [scope and reconciliation](NOTES.md). All paired interval files use 5,000 resamples with common cluster indices across seeds and fits. Contrasts are left minus right. The mean of per-trace centered relative errors differs from a ratio of pooled energies. F1 uses pooled matched spikes within seed. Bootstrap units are donors for human data and schedules or profiles for simulations.
* [Synthetic generation](generate_final.py), [locked hashes](locked.sha256), [manifest](fresh_manifest.csv), [scoring](final.py), [per-seed scores](final_seeds.csv), [audit](verified.csv). The first generator wrapper failed on argument parsing before generating data. The replacement uses the original 2 kHz voltage samples directly. [Table builder](table.py) reads versioned outputs.
* [Human baselines](baselines.py) and [normalized scratch control](scratch.py) require the existing training and validation caches. Fit jobs resume per draw and seed. The normalized scratch script uses PART=0,1,2 in separate invocations, then one invocation with PART unset to summarize. [Fit records](human_runs.csv) · [Validation](human.csv) · [Paired intervals](human_pairs.csv) · [Other-sweep diagnostic](within_pairs.csv) · [Normalized control](normalized_pairs.csv). No sealed donor assets are needed.
* [Circuit runner](circuits.sh), [simulation](circuit_data.py) and [scoring](coupled.py) use phase6/stress-v1 schedule archives and the local 30k weights. [Sweep](short.csv) · [Paired sweep](short_pairs.csv) · [All windows](long.csv) · [Paired windows](long_pairs.csv).
* [Event generation](event_sim.py), [evaluation](events.py), [all arms](events.csv), [paired controls](events_pairs.csv) and [interaction](interaction.csv). Local Phase 10 weights and Phase 11 event cases are required. Solver generation requires the HNN and NEURON environment in env.sh. All large simulation and optimizer caches stay local.

## Completion and comparison counts

One comparison means one contrast, regardless of seed, metric or bootstrap draws. Archived rows and repeated descriptions are not new statistical tests.

| Item | Status | Count |
|---|---|---:|
| 1. Canonical results | Historical ring, sparse and single-cell reconciliations. Unavailable archived fields shown as dashes or source references. | 3 reconciliations |
| 2. Human validation | Four primary baseline contrasts, other-sweep diagnostic, two initialization contrasts. No joint pretraining win. | 7 |
| 3. Circuit adaptation | Partial. Seven gains and sixteen paired windows completed. Full 30k retraining exceeded the projected time box, so these are 300-update adaptations. | 23 |
| 4. Event placement | Four frozen contrasts and one training interaction. | 5 |
| 5. Independent synthetic endpoint | One locked duration/schedule contrast. | 1 |
| 6. Reproduction | One tensor/metric match and one fresh-clone table replay. | 2 checks |
| 7. Documentation | No new experiment. | 0 |

Total: 36 experimental contrasts, three historical reconciliations and two reproduction checks. Only the locked synthetic contrast is confirmatory. The named confidence intervals condition on the trained seeds. Exploratory intervals do not control familywise error.
