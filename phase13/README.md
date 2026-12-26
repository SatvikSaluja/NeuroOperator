# Phase 13 replay

Run `bash phase13/rerun.sh` from the project root in a separate checkout. The command writes tables and figures to phase13 and resumes local work in phase13/cache. Do not mix caches from different machines when benchmarking. To repeat timing from scratch, use a clean checkout. The initial pilot is separate (`bash phase13/run.sh`).

The Linux research environment has eight logical processors numbered 0–7, Python 3.12, NumPy, SciPy, Matplotlib, CPU PyTorch, NEURON and HNN-Core with compiled mechanisms. Set ML and SIM to absolute Python executable paths or use env.sh defaults. Item 3 appends the SIM site-packages directory to ML, so both environments must be ABI compatible. Use GNU timeout, flock, xargs and Bash. Keep the computer on AC. Legacy Phase 10/11 imports honor the original battery, STOP-file and experiment date guards. After the cutoff the published tables remain available but training may abort. No GPU path was run.

The rerun consumes phase12/fit_inputs.npz and synthetic.npz (frozen GRU weights, original fit seconds and synthetic test inputs/outputs exported by pack.py). It trains the controls and lag encoders, recomputes the solver benchmarks and fitting searches, and generates their tables and figures. It does not retrain the frozen Phase 11 GRU. Do not run pack.py without the original research caches. Timing and wall-time-limited searches are machine dependent. An isolated cached run reproduced frontier, breakeven, controls, controls_pairs, inference, inference_pairs, continuous and continuous_pairs CSVs byte for byte. A second complete empty-cache run was not performed.

| Completed item | Comparisons | Output | Code |
|---|---:|---|---|
| CPU throughput | 30 matched ratios and 30 solver checks against reference | [Frontier](frontier.csv), [plot](frontier.png), [break-even](breakeven.csv), [raw timing](timings.csv) | [Timing](speed.py), [aggregation](frontier.py) |
| Prior work | 8 | [Table](controls.csv), [cost and seeds](control_seeds.csv), [intervals](controls_pairs.csv) | [Models](controls.py), [chirps](chirp.py) |
| Parameter fits | 13 | [Table](inference.csv), [plot](inference.png), [intervals](inference_pairs.csv), [cases](inference_cases.csv) | [Search](inverse.py) |
| Continuous inputs | 48 | [Table](continuous.csv), [cost](continuous_cost.csv), [intervals](continuous_pairs.csv) | [Encoder](continuous.py), [simulation](continuous_sim.py) |

129 comparisons in the expanded protocol plus three earlier pilot ratios. Count one comparison per pair and condition, not per endpoint or seed. No multiplicity correction. No remaining experimental item. GPU timing unavailable. See [preregistration and amendments](PLAN.md) and [methods and negative results](METHODS.md).
