# Scheduling amendment, 28 December 2026 UTC
Target Jan 2 07:28 UTC, retain Jan 18 hard cutoff. No changed scientific comparisons or scores. Lenovo keeps all primary and real cases. The Dell i5 owns all six one-thread arms of synthetic 10D and 30D profiles 12–31 inclusive (240 CPU hours) after matching the 1024-profile training replay to 1e-5 mV and passing the optimizer checks. Resume only on owner. All methods for each paired contrast use identical hardware. Hardware strata must accompany analyses. Do not interpret pooled cross-machine wall times or simultaneous jobs as uncontended scaling. CPU budget and all seeds, thresholds, scoring and splits per PROTOCOL.md. No new tuning. Three single-thread workers on Dell, memory ceiling 2900 MiB. Transfer completed synthetic numeric outputs only.
 
Lenovo keeps the previous search. Schedule remaining one-thread work alongside eight-thread fits after search completes. Use two disjoint eight-CPU affinity sets for parallel batches, background one-thread jobs fill spare cycles. Gradient fits use a parallel initial batch in eight-core mode then release pool during sequential Adam. Preserve checkpoints and skip complete files. No report until all 1392 files exist. Pauses, contention and network downtime can miss the target.

## Observed preflight and restart
All 1024 Dell training inputs matched exactly. Maximum absolute discrepancy over 4096 traces was 5.930047564106644e-10 mV. Two-worker generation took 138.74 seconds. Dell optimizer controls passed, center replay max 0. No scientific comparisons. Lenovo allocation audit checked 1392 distinct paths. On Dec 28 at handover 120 completed fits and 128 checkpoints were backed up in the local precluster cache. A partial minute per active fit can be lost at restart. Prior progress remains on disk.

On Lenovo the local phase14/cache/fit/distributed marker selects cluster.sh through the normal launch.sh. Resume with bash phase14/fitting/launch.sh only when fit14 is inactive. The two eight-CPU groups claim tasks using nonblocking locks. Dell pulls are attempted every 15 min using the local SSH key. To resume on the Dell after a reboot, in Ubuntu run from ~/neuro-i5, only if the unit is inactive and before cutoff

    systemd-run --user --collect --unit=fit14-dell --working-directory="$PWD" -p RuntimeMaxSec=432000 -p Nice=5 -p MemoryMax=2900M bash phase14/fitting/dell.sh

Recheck SSH forwarding if WSL addresses change. No automatic restart of Windows or WSL. Do not run the original unpartitioned queue while distributed work is active.
