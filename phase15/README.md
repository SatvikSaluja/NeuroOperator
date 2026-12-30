# Do accurate forecasts lead to useful experiments?

This exploratory study separates three questions. Do fitting errors concentrate in weak sensitivity directions? Can learned forecasts rank additional measurements? Does a good local rank improve parameter recovery? The biological check uses a separate voltage regression model and a different outcome.

## Execution

Read [the prospective specifications](PLAN.md) and [derivation](THEORY.md). Start from the repository root, with the existing Phase 14 simulator, ML environments, compiled mechanisms and local CMA dependency. Check the paths in env.sh. The simulator Python needs NEURON, HNN-Core, NumPy, SciPy, h5py and Python 3.11 or newer. The learning Python needs PyTorch, NumPy, SciPy, pandas, Matplotlib and CMA. A new machine also needs the archived Phase 14 estimates for the historical sensitivity check. The private caches and laptop credentials are excluded from Git.

* `bash phase15/status.sh remote` checks the local queue and counts saved Dell files. Omit remote for local only.
* `bash phase15/resume.sh distributed` resumes the three already provisioned machines with SSH aliases and local paths configured in the shell scripts. It expects 16 visible local logical CPUs. Only run on that setup. Keep all three machines plugged in. User services are transient and may require resumption after reboot.
* `bash phase15/rerun.sh` is the sequential alternative for the four systems and Allen. Add `legacy` for historical sensitivities. Use an isolated empty cache for a clean run. Do not run two orchestrators against the same cache. The experiment cutoff is January 18, 2027 UTC inclusive. Cache recovery restarts an interrupted model at the beginning of its fixed 600 updates. Reference generation resumes at file granularity.
* `source env.sh && "$ML" phase15/test.py` checks the certificate, utilities, train array sizes, split isolation, timing and acquisition interface. It requires completed training arrays. Review `journalctl --user -u UNIT` for failures. The initial policy generator passed the domain name into a legacy configuration reader and stopped before producing HNN policy data. The repaired wrapper clears those arguments. A first determinant test also indexed the loop counter as a matrix and was corrected.

## Interpretation

The numerical study uses a supplied nearby center and initial numerical Jacobian. The same noisy initial experiment and noise draws are available across methods. Candidate acquisition uses no unselected outcomes, except explicitly numerical oracle comparisons or paid numerical checks at the supplied center. Recovery uses a common numerical local linearization after acquisition. `calls` counts **additional** central-difference solves before acquisition only. A new protocol needs 2d derivative solves and one center trace for downstream recovery if not cached. Initial setup also costs 2d+1. Neural FD inference costs three times five times (2d+1) neural traces for the three-member ensemble. Training, policy simulation, hardware contention and nonuniform times preclude an end-to-end speed claim.

Forecast scores cover the five new protocols at each prior center. The ensemble is seed 0 in raw tables. Per-model seed averages differ from ensemble predictions. The horizon extension repeats the protocol. Measurement intervals change while neuron integration stays at .025 ms. The LV RK4 step follows the sample grid. Heat dynamics propagate three forced sine modes exactly for each piecewise-constant interval. FNO uses fixed mode count and a time channel. DeepONet interpolates its **inputs** to its fixed sensor count. This tests empirical transfer. No mesh-independence theorem follows.

D/E use five numerical Jacobians and the numerical weak control optimizes projected log determinant. Their rows and model-free policies appear only once, stored alongside FNO. Random verification uses exactly two candidate checks. Calibration may stop early. Regret is relative to the best of five **new** protocols, so a repeat can have negative regret. Noise, offset and missing-data rows reuse clean-anchor decisions and stress the recovery step. The interval mask is fixed for missing data. Neither an offset nor masked samples simulate all forms of measurement error.

## Policy references

The [DAD paper](https://proceedings.mlr.press/v139/foster21a.html) motivates the contrastive estimator, [Step-DAD](https://proceedings.mlr.press/v267/hedman25a.html) motivates local policy updating and [JADAI](https://proceedings.mlr.press/v306/bracher26a.html) motivates joint training. Here the action set is discrete and the horizon is one extra acquisition. The joint control uses a diagonal Gaussian log score. The adapted control uses local FNO slopes and exact initial Gaussian conditioning. These are restricted adaptations. The published multi-step algorithms and their original benchmark results have not been reproduced. No originality or superiority claim.

## Outputs

* [Weak subspace tables](weak/) from [the analyzer](weak.py) use ratios of pooled squared norms and profile resampling. Do not read a spectral split across a tie as unique. Physical coefficient scaling mixes units. The Gaussian null matches coordinate second moments, including bias. A fresh regional ridge fit is a separate estimator from the archived optimizers.
* [Allen sweep provenance](sources.json), [individual outcomes](allen.csv), [paired comparisons](allen_diff.csv) and [selector](allen.py). Only the initial and selected signals enter acquisition. Offline processing checks sweep validity and uses the prestimulus baseline of each target. Both-silent spike comparisons are undefined. Random-arm paired spike deltas require defined scores at every seed. Archived exclusions are metadata based and cannot rule out unrecorded aliases.
* [Model training](models.py), [predicted Jacobians](predict.py), [decision replay](evaluate.py), [statistics](report.py), [policy training](policy.py), [online refinement](adapt.py), [inverse controls](controls.py). Confidence intervals are descriptive with many comparisons. Simulated profiles are not independent cell templates.

## Exploratory results on December 30

[Six models across four systems](seed_means.csv) • [architecture rankings](ranking.csv) • [ensemble uncertainty](ensemble.csv) • [acquisitions](decisions.csv) • [paired differences](paired.csv) • [raw profile-level scores](raw/) • [failure detection](risk.csv) • [OOD classification](ood.csv) • [stress tests](stress_diff.csv).

![Forecast versus decision error](decisions.png)

See [the manuscript](STUDY.md) for interpretation. All comparisons are exploratory. The 600-update budget is deliberately common. It does not establish the best attainable performance of any architecture.

### Distributed sensitivity run

The Lenovo and two WSL Dells run independent deterministic simulations. The Dells began at four workers each, then used all eight logical CPUs each. The [early throughput snapshot](rate.txt) from [file timestamps](throughput.py) estimated 249,998 combined numerical integration steps per second before the increase and 325,928 afterward. These two windows are unequal and include changing jobs, so the ratio is operational telemetry. It cannot establish a controlled scaling law. We stopped using timestamps for throughput after importing Lenovo outputs. The [host check](hosts.txt) covers one matched profile on each Dell. The Lenovo filled the middle of the queue when its training cores became free. The i3 later helped finish 48 odd-profile cases from the i5 queue. Both transfers were restricted to the configured workers.

After all archives have arrived, run `source env.sh && "$SIM" phase15/weak.py && "$SIM" phase15/audit.py && "$SIM" phase15/check_complete.py`. The archived default-model reference available locally stores sensitivity RMS summaries, not default voltage arrays. We compared those summaries and replayed true and recovered voltages against the archived fitting arrays. The local archive is optional for the default RMS check. The distributed worker rerun uses the original slots, so mid-run load-balancing helpers need not run again.
