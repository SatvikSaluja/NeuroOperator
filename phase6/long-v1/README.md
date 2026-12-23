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
