# Fitting extension

[Claim](CLAIM.md) · [Protocol](PROTOCOL.md) · [Prior work](PRIOR_WORK.md) · [Audit](checks.md)

The original two-gain study runs separately. Its results do not answer this protocol. No fitted advantage established yet.

With the original research environments in env.sh, run `bash phase14/fitting/launch.sh` on this eight-logical-CPU Linux machine. Use `systemctl --user status fit14` and `journalctl --user -u fit14` for status. Interrupted jobs resume via the same command. The launcher assumes the committed Allen splits are staged. To stage recordings in an empty cache, use the simulator Python on windows.py and verify sweeps.json against the committed hashes and splits before launching. Do not rerun the prior human scorer. Training and search caches stay local. The physical setup depends on compiled HNN mechanisms. Stop via `systemctl --user stop fit14`.

The reporting script only forms comparisons with complete paired cohorts. Time ratios are descriptive discrete crossing-time ratios conditional on joint threshold attainment. Controls failing to reach threshold are reported separately. Counts of successes are not evidence for calibration.

## Fallback failed under every tested shift

[Calibration](cal_cases.csv) had 124/128 cells within 5 mV. The [committed cutoff](threshold.json) therefore accepted every case (the 1e99 sentinel). The [scorer](fallback.py) made zero fallback calls and added overhead to never-NEURON. The 90% target is marginal under exchangeability with exact synthetic fallback. It is not conditional reliability or a real-data guarantee.

| Condition | Within 5 mV | Mean RMSE mV |
|---|---:|---:|
| [Standard](standard_metrics.csv) | 95.31% | 1.250 |
| [Triangle](triangle_metrics.csv) | 25% | 22.146 |
| [Basket](basket_metrics.csv) | 0% | 30.981 |
| [256 ms](256_metrics.csv) | 14.06% | 11.980 |
| [512 ms](512_metrics.csv) | 0% | 15.710 |
| [Allen, default parameters](real_metrics.csv) | 5% | 13.620 |

The real default simulator also met the threshold on only 5% of cells. These are shifts under the frozen [protocol](FALLBACK.md). Real default scoring on one held-out sweep is separate from fitting, whose optimization settings remain locked. Twelve contrasts against always/never. Policy compute includes scoring and adds measured solver time only on referral. Duplicate inputs cannot establish robustness. The combined fitting plus calibrated fallback claim is unsupported under shift irrespective of search speed.

## Recovery and audit

Run `bash phase14/fitting/resume.sh` after shutdown with the original data cache and power connected. It skips active units, resumes fitting and finite differences, and queues the two fixed sensitivity controls. This excludes the earlier two-gain service. Monitor via `systemctl --user is-active fit14 diff14 sens14`. The fitting service processes eight independent one-CPU jobs before the eight-logical-CPU searches. In-flight checkpoint files under phase14/cache/fit/jobs are saved every 60 CPU seconds. Do not treat partial checkpoint results as paired comparisons. The original Phase 13 and two-gain studies have different CPU accounting. Contention during this extension also limits interpretation of the legacy two-gain wall-time results.

[Preliminary audit](audit.txt) · [Audit script](audit.py) · [Selection and overlap](select_cells.py) · [Panel](panel.json) · [Sweep assignments](sweeps.json) · [Fitting](run.py) · [Metrics](report.py) · [Gate](GATE.md)
