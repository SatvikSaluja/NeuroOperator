# Phase 12 evidence notes

## Three historical reconciliations

* **Ring.** Phase 6 wiring-v1 used separate E/I GRUs trained on isolated cells and pair inputs for 9,216 updates. Its online ring scored 5.738 mV on 128 schedules. Phase 11 used one shared 60-unit GRU trained on isolated templates for 7,200 cosine updates. Its 16 fresh schedules scored 17.630 mV with feedback suppressed and 6.475 mV with predicted feedback. Both arms had the same coupled target. Only that last pair is a controlled feedback comparison.
* **Sparse.** The same cohort and recipe differences apply to 5.720 mV in Phase 6 versus 16.517 and 8.035 mV in Phase 11. Both use four incoming edges with conductance divided by four. All these RMSEs average per-cell voltage errors. Phase 6 originally pooled centered energy across traces (ring .304, sparse .291). [Rescoring](historical.csv) instead averages per-trace ratios and adds strict F1 using [archived predictions](archive.py). The two normalization conventions are not interchangeable.
* **Single cells.** Phase 10's 3.262 mV used 512 training profiles starting at 41000, 7,200 cosine updates and 128 independent profiles starting at 43000. Phase 11's 2.163 used 512 new profiles starting at 51000, 30,000 updates and the 64-profile validation set starting at 42000. Both used GRU60 and the same voltage metric. Their difference confounds cohort and training. The [locked comparison](final_pairs.csv) instead holds the fresh 128 profiles and training data fixed. Duration and cosine schedule length change together.

## Weighting and controls

On [human validation](human.csv), each of 22 donors contributes equally. The 7.063 mV and .6542 historical values weight 145 sweeps equally. The same proxy predictions give 7.658 mV and .6922 with equal donor weights. Each draw uses 16 of 84 eligible training donors. Five draws and three seeds are repeated fits, not additional independent donors. Intervals condition on those fits. The older donor manifest was committed after development downloads began. No sealed test assets were used.

One fixed specification and zero validation tuning trials per method. GRUs and GLM receive 300 minibatch updates, adaptive LIF evaluates 300 seeded parameter sets by training voltage MSE, means have closed forms. Compute and inductive bias differ. GLM spikes come from thresholding autonomous history probabilities. Its voltage readout combines a passive linear fit and training spike template. The LIF exponential adaptation current follows each spike. Rest uses the observed first 8 ms. The training-cell mean averages centered fitting-cell responses. The [other-sweep diagnostic](within.csv) uses other traces of the same validation donor and cannot predict a completely new donor. Pretraining versus scratch compares the unnormalized matched pair. A better centered error alone did not pass the joint decision rule.

## Limits

The two 256 and 64 ms circuit arms start from the 30k weights and adapt for 300 updates. A full 256 ms restart projected beyond the task box. Clock scaling, training exposure and horizon changed together. The 3–4× historical boundary involved other weights. Here F1 below .90 first occurred at 2× and 2.5× respectively. The last 32 ms window favored the longer arm. Only eight continuous schedules were available. Window F1 excludes matches across boundaries.

Linear event splitting and triangular interpolation are mathematically equivalent. They yielded identical feature arrays. The cubic B-spline comparison includes zero in the RMSE interval. The [interaction](interaction.csv) is the difference between left-minus-fractional errors after fractional versus left training. It increased by 2.296 mV. This is short adaptation on L5, not evidence that linear placement is novel or universally best.

Historical results are exploratory here. Missing archived metrics are dashes. Intervals are percentile intervals conditional on trained seeds, pointwise across contrasts. No correction is made for the exploratory family. Early launch errors from argument parsing and variable-length archive keys were fixed before scoring. The circuit restart reused saved optimizer state.
