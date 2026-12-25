# Exploratory Phase 10 runs

Use bash phase10/resume.sh with one argument (grid, horizon or human) from the checkout with existing local caches and Phase 6 pretrained weights. Run only one copy per argument. After grid fitting run grid_report.py with the ML interpreter from env.sh. Grid scores are a snapshot of completed validation runs. Intervals require all three seeds. No endpoint data are used for pilot comparisons.

The initial human extraction returned zero valid traces because windows9.window depended on the calling module's global d. Fixed to use its dandi argument. The access log includes both attempts. The donor split was committed late (see HUMAN_RUN.md). Test assets remain excluded from the fitting runner.

The four grid labels are L2 pyramidal, L2 basket, L5 pyramidal and L5 basket in order. Across all 100 matched profiles and four inputs each, the maximum absolute difference between the two basket reference arrays was 0 mV. Holding out one basket label retains equivalent dynamics. Use held=4 for exclusion of both. Held=-1 includes all labels. The 16 kHz reference interpolates the 0.025 ms solver grid. All models consume 2 kHz inputs, so these results address output sampling only. Parameter counts differ. Training uses 300 updates from scratch and results cannot be compared directly to 7200-step adapted L5 models. No claims of real-time operation. Rows for rest repeat across models. Spike F1 uses 0 mV crossings and tolerances ±1 and ±0.5 ms. At 1 kHz the stricter metric requires the exact bin.

Historical rescore and cold retrain are exploratory. The one-seed cold recipe did not reproduce warm continuation. Only the matched input-family error fell by more than half. Threshold and parameter extrapolation faults persisted. Horizon windows extrapolate the clock as well as the recurrent state, so drift cannot be attributed solely to recurrence.

Human train/validation extraction found 651 windows across 84 train and 22 validation assets. The original draw loop skips missing donors. Use ELIGIBLE=1 bash phase10/resume.sh human for the secondary cohort. Both validation CSVs are partial snapshots, with pooled spike F1 and trace-weighted errors. Zero-shot rows are identical across the two tables. The current pretrained state is the archived Phase 6 GRU, not the Phase 9 adapted L5 model. Missing clocks and units require independent confirmation before interpreting timing. There is no final donor score. The final test set remains unopened.

The first grid seed reduced macro RMSE from 16.96 to 15.52 mV at 2 kHz, below the 10% improvement threshold. On the joint basket exclusion it increased from 26.07 to 27.83 mV. These pilot differences have no three-seed interval yet.

## Completed grid pilot and independent extension

The 72-run pilot showed opposite results on the two main 2 kHz comparisons. Relative to GRU24, the larger multiscale model reduced all-label RMSE by 1.795 mV (paired profile bootstrap improvement 1.603 to 1.978) but increased RMSE by 1.294 mV (1.075 to 1.520) with both basket labels excluded. The pilot intervals condition on the three fitted seeds, with 24 validation profiles and no multiplicity adjustment. See grid_intervals.csv and grid_report.py. The old interim descriptions above are historical.

Run bash phase10/matched.sh for the independent size control. The script resumes from local checkpoints, verifies paired inputs, and scores only after nine complete fits. See MATCHED.md. The initial generation progress counter printed zero because evaluation errors were deliberately skipped on new data. verify_matched.py counted 2112 archives with four trajectories apiece and 704 distinct profile inputs. Hash checks detect exact duplicate inputs only. The full manifest is saved in matched_manifest.csv.
