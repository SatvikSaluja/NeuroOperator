# Fitting extension

[Claim](CLAIM.md) · [Protocol](PROTOCOL.md) · [Prior work](PRIOR_WORK.md) · [Audit](checks.md)

The original two-gain study runs separately. Its results do not answer this protocol. No fitted advantage established yet.

With the original research environments in env.sh, run `bash phase14/fitting/launch.sh` on this eight-logical-CPU Linux machine. Use `systemctl --user status fit14` and `journalctl --user -u fit14` for status. Interrupted jobs resume via the same command. The launcher assumes the committed Allen splits are staged. To stage recordings in an empty cache, use the simulator Python on windows.py and verify sweeps.json against the committed hashes and splits before launching. Do not rerun the prior human scorer. Training and search caches stay local. The physical setup depends on compiled HNN mechanisms. Stop via `systemctl --user stop fit14`.

The reporting script only forms comparisons with complete paired cohorts. Time ratios are descriptive discrete crossing-time ratios conditional on joint threshold attainment. Controls failing to reach threshold are reported separately. Counts of successes are not evidence for calibration.
