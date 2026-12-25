# Phase III reproduction

Run from the repository root on Linux using the environments described in the [original instructions](../README.md) and [Phase II](../phase2/README.md). SIM points to Python with NEURON and adjacent nrnivmodl. ML points to Python with PyTorch and the scientific stack. Use absolute paths when working in a separate clone. Run setup before importing the pinned HNN source. Only load trusted archives.

```bash
sha256sum --quiet -c phase3/SHA256SUMS
bash setup.sh
source phase3/env.sh
"$ML" phase3/tests.py
"$ML" phase3/refit.py
```

The refit regenerates event features, fits graph seed 11 in a temporary directory and checks every weight and the full validation history. Exact floating point agreement may depend on the installed libraries and CPU. To rerun the study in a disposable clone use `bash phase3/run.sh`. Existing simulations and checkpoints enable resumption. For a clean Phase III run move phase3/data and phase3/ck out of that clone before running the script. Retain Phase I and II inputs and models. Cached files assume the supplied configuration. Start from a fresh clone for any changed settings. The pipeline rewrites metrics, figures and timings. Check hashes before rerunning. Historical logs, excluded pilots and trial timings are archival.

## Record

* ../docs/plans/phase3/PLAN.md distinguishes the initial gate and exploratory follow-up. design.py selects data, generate.py expands nodes.csv and edges.csv and applies interventions. JSON rows contain tag, index, parameter vector and integration step. NPZ files store parameters p, input times e, step dt, two layer traces y at 0.25 ms, elapsed seconds and process peak RSS.
* Simulation counts are 24 pilot, 576 main, 320 detailed replays, 360 coarse, 160 coarse contrasts, 384 coarse candidates and 48 detailed confirmations. The main set includes 64 original and 64 reassigned cases, 192 training perturbations, 192 test perturbations at two scales and 64 mixed corners.
* graph.py and fit.py implement the controlled temporal models. ck contains weights, normalization and histories. assess.py and sensitivity.py produce forward, paired, effects, interaction and sensitivity tables. inference.py produces discrete posteriors and replay jobs. Uncertainty intervals resample entire cases.
* multifidelity.py trains direct, joint residual and upper-only residual ensembles. lowcheck.py computes paired effects. followup.py runs the smaller inverse protocol. controls.py supplies linear controls, paired intervals and support diagnostics. Use results/comparisons.csv for constrained minus comparator and results/inverse_pairs.csv for the explicitly named ordered comparisons.
* bench.py profiles execution. figures3.py rebuilds figures and Faculty.pdf. The editable paper and literature are REPORT.md and REVIEW.md. Regenerate Word from phase3 with `pandoc REPORT.md REVIEW.md --toc -o NeuroOperator-III.docx`.
* The initial excluded screen applied b too broadly to basket inputs. results/invalid-mask-pilot.pt and screen.log preserve it. The final mask restricts b to the specified deep pathway. A preliminary coarse-loader length error stopped before fitting and a benchmark invocation required correction. Only the 33 completed production fits enter summaries. Undefined normalized metrics for zero sensitivities carry no directional meaning.

## CV wording

Evaluated connectivity-aware cortical surrogates with 1,872 new HNN-Core simulations and matched event reassignments. A constrained multi-fidelity correction reduced mean relative dipole error from 0.385 to 0.274 on 64 held-out schedules. Independent replays found no clear gain-recovery advantage over coarse simulation.
