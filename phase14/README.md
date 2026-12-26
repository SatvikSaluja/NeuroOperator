# Prospective follow-up

[Protocol](PLAN.md) names three primary contrasts. All prior Phase 13 ratios and paired comparisons are exploratory. Repeating inference on known profiles limits the scope of even the prospective long-budget contrast.

## Frozen human evaluation

The [access log](access.jsonl) has 29 downloads, hashes and opens. The [one-time scorer](sealed.py) first replayed all 30 validation predictions against the [frozen files](locked.sha256). A CLI conflict before any downloads was fixed. All assets were opened once. No replacement donors. The [donor record](human_donors.json) stores scores and failed sweep identifiers, no waveforms. 18 donors contributed 98 sweeps. Eleven had no eligible sweep. The rectangular-step checks rejected 1696 sweeps for edge count and 337 for shape. Native recording units and clocks follow the original DANDI assumptions. This is an exploratory change from the original Phase 10 protocol. Assignment was committed after train/validation retrieval began. No human test data remain sealed in this cohort.

[Results](human.csv) use the Phase 11/12 GRU24, not the synthetic GRU60. It receives measured pre-stimulus voltage via the offset correction. Pretraining improved mean donor RMSE by 0.121 mV vs scratch (pointwise 95% paired donor interval 0.054–0.195), with centered relative error 0.599 vs 0.634. Neither recovered spikes at ±1 or ±0.5 ms. See [paired intervals](human_pairs.csv) and [individual metrics](human_ci.csv). Three comparisons. Do not rerun the scorer or tune on these results.

## Matched accuracy

Reanalysis of existing [eight-logical-CPU throughput](../phase13/breakeven.csv) against [solver errors](../phase13/frontier.csv), using [timing](../phase13/speed.py) and [matching](../phase13/frontier.py). No new contrasts. On eight 64 ms L5 examples the GRU had 1.832 mV RMSE. The only eligible tested solver was the 0.025 ms reference itself. The next best error was CVODE 1e-5 at 1.984 mV. Eight solver processes took 8.202 ms per trace. PyTorch with eight threads took 2.265 ms at batch one and 0.174 ms per trace at batch 256, ratios 3.62× and 47.10×. This is throughput, with repeated inputs at large batch sizes. The guest exposes four physical cores, eight logical CPUs.

## Outside the training range

On 32 synthetic L5 pyramidal profiles with both gains outside the training box, the ten-second gain MAEs were 0.05051 for the solver optimizer, 0.02739 GRU, 0.02122 hybrid and 0.03698 uniform random. Even random search beat the solver optimizer. These are [budgeted search results](outside-inference.csv), not evidence that the GRU is more accurate than NEURON. Search bounds were widened for all four methods. Interval and replay metrics are in [paired contrasts](outside-inference_pairs.csv) and [individual fits](outside-inference_cases.csv). [Search code](search.py) pins each worker to one logical CPU, but workers share physical cores and overlap training. Wall-time budgets and differing contention limit interpretation across jobs. The top-four search ranges are not posterior intervals. Three exploratory contrasts.

## Unseen template

The [basket experiment](basket-inference.csv) reversed the extrapolation result. Solver gain MAE 0.00629, hybrid 0.00803, GRU 0.13446 and random 0.01538. The hybrid minus solver interval [−0.00057, 0.00408] crossed zero. The GRU alone failed badly, with independent replay RMSE 21.24 mV. The unseen one-hot code had no training examples. See [paired results](basket-inference_pairs.csv), [individual fits](basket-inference_cases.csv) and [search code](search.py). Three exploratory contrasts.

## Million-parameter comparison

All three methods selected .002 on validation among the two fixed options. All were retrained for 3000 updates per seed. The fresh 768 traces span 64 profiles, three familiar templates and four drive families. The [GRU, TCN and Fourier models](train14.py) respectively used 999965, 991073 and 998465 real parameters. Their [mean trace RMSE](models.csv) was 3.485, 4.933 and 7.347 mV. Primary GRU minus TCN −1.448 mV, [multiplicity-adjusted interval](primary_models.csv) [−1.670, −1.249]. See [all pilot and fit results](training.csv) and [paired comparisons](models_pairs.csv). Two architecture contrasts plus three exploratory validation choices. This budget does not establish convergence or a scaling law. The earlier small GRU trained ten times longer on a different test cohort.

## Leave-one-template-out

Fold numbers 0–3 denote L2 pyramidal, L2 basket, L5 pyramidal, L5 basket. Training and evaluation use disjoint profiles. The shared representation adds learned layer and pyramidal/basket vectors. In four held-out folds, RMSE fell in three but rose for L5 pyramidal. On L2 pyramidal, 1 ms F1 dropped despite lower RMSE. For L5 basket, the primary reduction was 2.339 mV [2.081, 2.584], but 25.297 mV and 0.250 spike F1 at ±1 ms failed the joint acceptance gate. This is not a fix. The learned factors can share net effects across templates, but cannot identify arbitrary morphology from class and layer alone. See [generator](generate.py), [fitting](train14.py), [scores](models.csv) and [adjusted intervals](primary_models.csv).

Run `bash phase14/train.sh` for training and `bash phase14/launch.sh` to resume the separate systemd search queue on the original Linux research machine before the cutoff. Local caches are required to resume. Do not relaunch a running unit. Use `journalctl --user -u neuro14-search` to inspect it. The human evaluation is excluded from both runners.
