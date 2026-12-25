# Phase 10 preregistration, 25 December 2026

Freeze before Phase 10 fitting. New methods have no access to final cohorts. Use seeds 11/29/67 and cosine decay over a fixed update count unless a prior preregistration defines a paired control. Report raw RMSE in mV, per-trace mean-removed relative L2, and pooled spike F1 at ±1 ms and ±0.5 ms. Paired confidence intervals resample the independent profile/donor, not correlated traces. Publish every seed, input family, run and failure.

## 0.1 Recipe and 0.3 clean retrain

The late-training learning-rate path is the fixed 4,800-update cosine path in phase9/long.py. No endpoint, seed, selection or data change. First reproduce continuation weights. For one headline cosine seed, create a new empty isolated directory. Restore the archived start checkpoint and training cohort, then regenerate fresh test simulations and fit. Acceptance is identical tensors (absolute tolerance zero) and all independently recomputed metrics identical to 1e-9 except timing. Archive hashes before and after. A failed fresh build is reported as such.

## 0.2 Existing fault rescoring

The only archived cosine-recipe checkpoints target isolated L5 cells. They cannot represent the 16-cell recurrent stress operator, sparse schedules, or different input encoders. Do not relabel recurrent faults by scoring an architecture mismatch. Run phase10/fault_audit.py on every old fault row and report compatibility. A fault is undertraining only if the same task and threshold is retested with three seeds and failure shrinks by more than half.

## 1 Horizon

Hypothesis: each frozen operator's window error remains below its registered within-horizon median + 2 mV before its training horizon, then increases after that horizon. Consecutive 32 ms windows. Training horizons 64, 128, 256 ms. Evaluation at 256, 512 ms using new, separately seeded currents/events. Three seeds, 256 independent profiles, four input types, profile-level paired intervals. Fixed architecture, 7,200 optimizer updates, cosine schedule over the full budget. Train data are prefixes of their chosen duration. Reserve endpoint cohorts before fitting. Same dt. Primary errors are voltage mV and centered relative L2. Event F1 is diagnostic. Prediction supported only if post-boundary rise exceeds 2 mV and the pre-boundary interval contains zero slope for all three horizons. No model choice by endpoint.

## 2 Four cell types

Cell identities are layer 2/5 pyramidal and layer 2/5 basket cells in bundled HNN-Core. First conduct a 12-profile/type pilot using common drive and gain indices. Type-embedding, per-type, shared and held-out-type arms receive 7,200 updates, three seeds. Held-out rotations leave a whole type out. Few-shot Ns 1/2/4/8/16, five fixed draws, same held-out profiles. Validation and final profiles separated by index and stimulus seed. Track L2 voltage forgetting, per-type errors and F1 at ±1 and ±0.5 ms. Claim transfer only if held-out performance beats resting baseline on both errors with profile-paired 95% interval below zero. Stop expansion if any type has >100 mV RMSE or numerical failure >5%. Defer if more than two types fail the pilot.

## 3 Coupling

Use Phase 8 sparse ring setup and saved coupling levels. Compare baseline, rollout retraining, scheduled sampling, timing noise and growth penalty. Three seeds, identical 64 schedules, fixed eight-epoch cosine budget and paired thresholds. Failure definition stays the Phase 8 definition. A boundary shift requires ≥0.5x and same direction in every seed. Skip if stored current data lacks full per-step recurrent state and verified target events.

## 4 Range

New Sobol gain profiles, nested boxes [0.75,1.25] and [0.5,1.5] versus original [0.85,1.15]. 512 train, 128 validation, 128 final per box, same 7,200 updates and three seeds. Test errors binned by distance outside each box. Show performance inside original range separately. No threshold based on final.

## 5 Architecture

FNO, DeepONet, TCN, GRU plus transformer and SSM. Equal parameter count ±10%, 7,200 updates, cosine, three seeds, same 512 train and 128 validation plus separate final cohort. Freeze architectures before final simulation. If matching fails, list actual counts and stop that family. Report train/inference time, RMSE, relative error and both F1 tolerances. This section is exploratory under the deadline.

## 6 Human

Phase 9 donors are permanently ineligible for sealed evaluation. Hash Allen donor IDs with a committed salt and publish assignment before downloading/opening any new NWB. Target ≥6 distinct donors in each train/validation/test split, stratified only by metadata. If insufficient, make no supervised three-way claim. Do not inspect held-out NWBs or summaries before the one final scoring script. Log every access by file hash and purpose. Five training-cell draws for 0/1/2/4/8/16 are drawn within train donors. Evaluate only entirely held-out donors. Equal tuning trial count/budgets for GLM, LIF/AdEx, GRU and fine-tuning. Donor bootstrap CIs. Domain features and simulator matching use training donors only. Expected human gains remain modest, intervals broad or null.

## Stopping and claims

New simulation stops 31 December 2026 20:00 UTC or battery below 35% while discharging. After cutoff, no experiments. Checkpoint every 100 updates and atomically cache each simulation. Report everything. Human test access count must equal one at the final evaluation stage or the sealed claim is invalid.
