# Extending optimization on a fixed training set

[Study design](plan.md) · [Paired estimates](paired.csv) · [All schedules](cases.csv) · [Seed results](seed.csv) · [Time windows](windows.csv)

On a fresh cohort of 256 sixteen-cell rings, increasing the matched GRUs' fine-tuning budget from 576 to 2,304 updates reduced voltage RMSE by **1.309 mV** (95% paired interval 1.220–1.401). Mean error fell on 252 schedules. Spike F1 increased from .890 to .918.

| Fine-tuning updates | Mean per-cell RMSE (mV) | Spike F1 within 1 ms |
|---:|---:|---:|
| 576 | 9.239 | .890 |
| 1,152 | 8.579 | .905 |
| 2,304 | 7.930 | .918 |

![Mean voltage error and spike timing](updates.png)

The added training used the same 1,536 matched cell-pair schedules. Starting from the earlier 576-update weights, AdamW restarted with a fresh cosine schedule. The comparison includes the optimizer restart. It does not establish how much of the gain was due solely to the update count. Each model generated its own spikes during closed-loop deployment. All 256 coupled numerical trajectories passed exact event-list replay. The audit independently recalculated the primary difference from saved predictions.

Mean RMSE in successive 16 ms windows at 2,304 updates was 5.12, 6.83, 7.69 and 6.38 mV. All four improved over the earlier model. The error peaked during the third window, so monotonic drift is not supported over this short horizon. This result concerns synthetic somatic voltage in a sparse ring. It cannot establish circuit-parameter identifiability or a speedup over a different simulator.

Use `bash phase6/long.sh` after generating the scale-v1 assets. A [separate continuation](../long-v2/plan.md) evaluates another two doublings on a new cohort. Use `python3 phase6/progress.py` to see workers, epochs and completed forecasts. After an interruption, `bash phase6/extend.sh` resumes the second study from local state. The job lock rejects duplicate runners. A phase6/STOP file requests a cooperative stop.

## Holdout and metric audit

**Scope of transfer.** The original training cells were isolated L2 pyramidal and basket templates. Fine-tuning used their responses to inputs from reciprocal E–I pairs. Each 16-cell test graph is an alternating directed cycle, with one incoming and one outgoing edge per cell. A cycle of length 16 differs from a reciprocal pair, but all 256 test schedules share one wiring pattern. The nominal synaptic weights (0.007 and 0.022), four-bin delay and receptor assignments are unchanged. All 4,096 test cell gain vectors were distinct from the original training and validation draws and the 1,536 fine-tuning pairs. These four gains multiply AMPA, GABA-A and soma sodium and potassium conductances within the same ranges. These are held-out parameter draws and transfer in cycle length. They provide no evidence about previously unseen cell types, arbitrary connectivity or extrapolation beyond those gain ranges.

The separate morphology experiment held out 32 synthetic configurations of one template. Its six factors were apical length, basal length, dendritic diameter, capacitance and two soma channel gains. The template and segment topology remained fixed. The probe arm measured each new cell with 12 independent pulses.

**Checkpoint policy.** Commit 3865fc1 contains the plan and split definition before generation. The training implementation was committed subsequently in f04c58d. It reads pair training arrays and the initial checkpoint. It saves epochs 12 and 36 without testing on rings. The original isolated-cell weights were chosen by validation MSE. The last extension checkpoint was written at 04:55:24 UTC on Dec 23 and the first saved test forecast at 04:55:36. All three update counts are shown above. Prior study results informed later training budgets, so inference about additional updates requires the fresh long-v2 test. The comparison of 144 versus 576 updates in scale-v1 reused that earlier test and is exploratory.

**Error scale.** Mean RMSE computes the temporal RMSE of each cell separately before averaging. At 2,304 updates the three-seed mean was 7.93 mV. Pooling squared errors across cells before taking the square root gives 9.76 mV. Reference voltage spanned −83.91 to +49.05 mV across all samples. Median within-trace span was 116.82 mV. Averaging individual trace relative L2 errors gives 12.66%. The pooled norm ratio is 15.52%. Dividing the same pooled residual norm by the norm of the reference after removing each trace’s mean gives 39.67%. The latter avoids credit from a large resting offset and still penalizes voltage bias.

**Exploratory timing checks.** Upward zero crossings are matched one-to-one within an inclusive ±1 ms. F1 was .918 at that tolerance, .891 at ±0.5 ms and .658 requiring the same bin. Samples within ±1 ms of either a predicted or a reference crossing comprised 12.6% of observations and accounted for 75.1% of squared error. Choosing a separate best lag of −0.5, 0 or +0.5 ms per trace on common interior samples removed 6.4% of squared error. Allowing a different lag per reference spike on its nearest ±1.5 ms neighborhood instead removed 15.9%. These retrospective alignments use the answer. They do not correct missed spikes, larger timing deviations or waveform distortions and do not identify unique causal shares.

[Per-seed audit](audit.csv) · [Recomputation script](../long_metrics.py). Run `source env.sh && "$ML" phase6/long_metrics.py` after generating the local caches. The script also checks the second cohort's parameter draws without loading its targets.
