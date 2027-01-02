# Reading the results

* **Sweep** is a recording during one stimulus. A forecasting query uses three earlier sweeps and predicts the next response. A reconstruction query can use later measurements in the same sweep.
* **Gain** multiplies the standard sodium or potassium conductance. A gain of 1.05 means five percent above its model baseline. A drive is the current amplitude supplied to the simulated cell.
* **Crossing** is a sampled transition from below zero to zero or above. **Consensus peak** is a waveform event supported by two detectors. **Recall** is the fraction of reference events matched. **F1** is the harmonic mean of precision and recall when defined.
* **MAE** averages absolute differences. **MSE** averages squared differences, increasing sensitivity to large errors. **RMSE** takes its square root. **CRPS** integrates squared differences between the predicted cumulative distribution and the observed step function. Lower is better for these four metrics.
* **Likelihood** scores how compatible the observations are with each candidate. **Posterior** is the normalized product of prior and likelihood. **NLL** equals minus the natural logarithm of the posterior probability assigned to the true candidate in this experiment.
* **Content** is probability assigned to the selected set. **Coverage** is the proportion of sets containing the actual generating pair. Discrete sets targeting at least 90% may contain nearly 100% probability.
* **P99** is the 99th percentile. Worst 1% is the mean of the largest ceiling(n/100) errors. A percentile locates the cutoff while the tail mean measures severity.
* **Calibration** compares assigned probabilities with empirical frequencies under repeated trials. Agreement in aggregate can hide poor performance in individual groups.
* **Paired comparison** evaluates both methods on the same unit. Family intervals account for the specified group of comparisons. **Noninferiority** checks whether the upper bound on extra loss stays below an agreed margin.
* **Paired interval** resamples whole simulated cases while keeping the methods together. A positive A10 minus sparse MAE difference favors sparse inference. A negative coverage difference means fewer sets contained the truth.
* **Wilson interval** bounds uncertainty in an observed success fraction even when a small group has no recorded failures. These cell-specific 95% intervals have no simultaneous grid-wide guarantee.
* **Practical margin** is a minimum improvement required for adoption, in addition to the statistical interval criterion. A method can pass one condition and fail the other.
