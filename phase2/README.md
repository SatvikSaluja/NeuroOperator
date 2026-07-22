# NeuroOperator Phase II

[Research report](REPORT.md) · [Audit](AUDIT.md) · [Methods](METHODS.md) · [Literature](REVIEW.md) · [Faculty slides](Faculty.pdf)

Run from the repository root. The Phase I tree and its checksum manifest are unchanged. This extension reuses data/, out/, models.py, train.py, evaluate.py, inverse.py and the same vendored simulator. See ../README.md for Python 3.12 and installation. In this workspace the preinstalled simulators and PyTorch environment work directly.

```bash
sha256sum -c SHA256SUMS --quiet
sha256sum -c phase2/SHA256SUMS --quiet
source phase2/env.sh
"$ML" phase2/tests.py
"$ML" phase2/reproduce.py
```

For full execution, run **bash phase2/run.sh**. It reuses simulations and completed checkpoints. For a clean Phase II replication in a separate clone, move phase2/sim, phase2/checkpoints and phase2/results to a separate backup directory there first. Keep Phase I assets and phase2/fits.json. Saved split and checkpoint names assume exactly the archived configuration. Avoid mixing revisions. The run script prints diagnostics to stdout. Redirect to a new log for replication. Original trial timings and interactive launch scripts are historical, and overlapping worker schedules will differ. Single-seed training is restarted after an interruption. Each finalized file is written by rename. No remote services are needed after installation.

|Artifact|Interpretation|
|---|---|
|pilot, train, hold, common, replay, mixed, intervene, replicate JSON|Simulation rows [key,index,parameters,auxiliary seed]. Parameters [proximal gain, inhibitory gain, proximal mean, distal mean, seed, double]. Auxiliary seed is base for distal draw in acquire.py, shuffle key in intervene.py.|
|sim/*.npz|Layer traces y, 321 samples by .25 ms per layer. e contains 24 proximal, 21 distal and 24 optional second proximal times by GID offset with −1000 absence sentinel. p gives parameters. seconds and rss are per-worker wall time and cumulative process high-water KiB. pre is available for standard runs only.|
|fits.json, checkpoints/|Full fit registry. Task, representation, architecture, training count, loss, time bins. Each .pt contains best model state, scaling, seed, timing, history every 40 steps [step, last training batch loss, validation relative L2, latency, power error]. impulse.npy contains fitted baseline coefficients.|
|results/ablation.csv|All 47 neural fits at validation selection. Different rows are dependent.|
|scores.csv, paired.csv, baselines.csv, predictions.npz|Primary forward results, paired differences, baselines and raw predictions. Arrays in predictions have member, case, layer, time axes or case, layer, time after member averaging. Blank time windows in fine rows are intentional.|
|audit.txt, intervene.log, geometry.csv, geometry.txt, importance.csv, resolution.txt|Variance, spatial tests, event-group shuffles, grid transfer. Group indices 0–6 follow METHODS.|
|intervals.csv, draws.npz, distribution.csv|Conformal bands, conditional trajectory samples and scores. Draws are case by realization by aggregate time.|
|inverse.csv, sensitivity.csv, posterior.npz, new_posterior.npz, mixed.txt, replays.log|Fixed-library analysis, finite differences, mixed-schedule inversion and replay. Stored posterior mass is in ascending gain order with inhibitory gain changing fastest. posterior.npz has realization-major rows. new_posterior uses case, draw, candidate.|
|benchmark.txt, cost.txt, reproduction.txt, refit.txt|Final CPU profile, earlier partial profile, original archive checks and independent Phase II refit. benchmark.txt supersedes cost.txt.|

The first diagnostic load of a new checkpoint failed under weights-only loading due to a NumPy scalar in metadata. The writer now converts validation loss to float and the generated checkpoints were converted. The first sensitivity computation warned about division by zero. An exactly rank-deficient sensitivity matrix has infinite condition number and is retained. No failed scientific comparison was filtered out. Slight run-time differences do not imply changes to training predictions.

Phase II is an exploratory simulation study. No clinical use, full-scale prediction or prospective experiment selection is supported.
