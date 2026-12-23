# Prospective memory replication, 23 December 2026

Freeze the scratch short and reset_scratch weights from the matched study before simulation, seeds 11/29/67. No adaptation, stopping decisions or calibration. Use 96 additional L5 parameter profiles from the unchanged test generator, indices 8100000 through 8100383 in consecutive groups of four. Share the first profile in each group across step, ramp, noise and synaptic-like drives. Retain all 384 traces. This tests new draws within a single simulator template. It cannot establish transfer to biological cells.

Cross training policy with inference policy (carry or zero state every 16 ms). All arms retain identical conductance features and use 16 ms chunks. Primary contrast is carry-trained/carry versus reset-trained/reset. Secondary contrasts compare carry versus reset inference within each checkpoint. The latter expose reliance on state under a policy shift. Resetting may itself induce distribution shift.

For each contrast report mean per-trace RMSE in mV and centered relative L2, first averaging drives and seeds per profile. Draw 10000 paired profile bootstrap samples with RNG 812. Require upper endpoint below zero on both metrics for a replicated benefit, with Bonferroni percentile intervals across all six comparisons (family alpha .05). Report individual seed and drive results plus descriptive pooled spike F1 at ±1 ms. Stop on nonfinite voltage or zero centered target norm. Do not change specification after outcomes. Retain the 35% discharging pause and December 29 20 UTC cutoff.

Run `bash phase8/replicate.sh` on the original workspace with the six frozen local checkpoints in phase8/cache. Verify hashes before running. No fresh training substitution. Outputs are replica_scores.csv and replica_pairs.csv in phase8. The cache resumes by complete profile.

## Outcome

Both primary bounds cleared zero in favor of carrying state. Relative to training and evaluating with resets, carrying throughout reduced RMSE by 1.88 mV [1.64, 2.13] and centered relative error by .102 [.039, .158]. Resetting a frozen carry-trained model cost 3.35 mV [3.09, 3.62]. Carrying state in a reset-trained model improved RMSE by only .34 mV [.16, .52]. This last comparison is descriptive relative to the preceding contrast. No difference-of-differences was registered.

The scratch fits remain poor spike predictors. Seeds 29 and 67 had zero pooled F1 at ±1 ms for every policy. The memory comparison concerns voltage and does not establish faithful spike recovery. The adapted models in [the optimization study](DEPTH.md) use different initialization, gradient horizon and evaluation profiles.

See [all six contrasts](replica_pairs.csv) and [all seeds](replica_scores.csv). For a fresh checkout, the [combined runner](reproduce_depth.sh) extracts the original frozen checkpoints before starting.
