# Scheduling amendment, 28 December 2026 UTC
Target Jan 2 07:28 UTC, retain Jan 18 hard cutoff. No changed scientific comparisons or scores. Lenovo keeps all primary and real cases. The Dell i5 owns all six one-thread arms of synthetic 10D and 30D profiles 12–31 inclusive (240 CPU hours) after matching the 1024-profile training replay to 1e-5 mV and passing the optimizer checks. Resume only on owner. All methods for each paired contrast use identical hardware. Hardware strata must accompany analyses. Do not interpret pooled cross-machine wall times or simultaneous jobs as uncontended scaling. CPU budget and all seeds, thresholds, scoring and splits per PROTOCOL.md. No new tuning. Three single-thread workers on Dell, memory ceiling 2900 MiB. Transfer completed synthetic numeric outputs only.
 
Lenovo keeps the previous search. Schedule remaining one-thread work alongside eight-thread fits after search completes. Use two disjoint eight-CPU affinity sets for parallel batches, background one-thread jobs fill spare cycles. Gradient fits use a parallel initial batch in eight-core mode then release pool during sequential Adam. Preserve checkpoints and skip complete files. No report until all 1392 files exist. Pauses, contention and network downtime can miss the target.

## Observed preflight and restart
All 1024 Dell training inputs matched exactly. Maximum absolute discrepancy over 4096 traces was 5.930047564106644e-10 mV. Two-worker generation took 138.74 seconds. Dell optimizer controls passed, center replay max 0. No scientific comparisons. Lenovo allocation audit checked 1392 distinct paths. On Dec 28 at handover 120 completed fits and 128 checkpoints were backed up in the local precluster cache. A partial minute per active fit can be lost at restart. Prior progress remains on disk.

On Lenovo the local phase14/cache/fit/distributed marker selects cluster.sh through the normal launch.sh. Resume with bash phase14/fitting/launch.sh only when fit14 is inactive. The two eight-CPU groups claim tasks using nonblocking locks. Dell pulls are attempted every 15 min using the local SSH key. To resume on the Dell after a reboot, in Ubuntu run from ~/neuro-i5, only if the unit is inactive and before cutoff

    systemd-run --user --collect --unit=fit14-dell --working-directory="$PWD" -p RuntimeMaxSec=432000 -p Nice=5 -p MemoryMax=2900M bash phase14/fitting/dell.sh

Recheck SSH forwarding if WSL addresses change. No automatic restart of Windows or WSL. Do not run the original unpartitioned queue while distributed work is active.

## i3 amendment before any eight-core fit
Assign all six eight-worker arms of synthetic 10D and 30D cases 16–31 to the i3 (192 CPU hours). No primary or real-cell data. Require the six existing optimizer checks and the original replay tolerance on profiles 0–7 with one and two workers. Log both pilot timings including startup, one exploratory throughput comparison. No new statistical contrasts. Launch only on AC with eight logical CPUs, 5200 MiB cap, nice 8, 115 h maximum. Checkpoint and pause on loss of AC. Keep the solver, snapshots and CPU accounting unchanged. Compare within each host only. Cross-host speed ratios are confounded. Collect completed numeric records separately. Allocation marker on Lenovo is phase14/cache/fit/i3-enabled. If the Dell fails, retain partial checkpoints and do not silently replace its results.

i3 preflight passed six optimizer controls. Replay pilot (i5.py batch function, launched by i3.sh) took 1.294 s vs 0.761 s for 32 traces, max error 1.39e-11 mV. This is within-host startup-inclusive throughput, not full fitting acceleration. On the i3, resume from ~/neuro-i3 only when inactive, on AC and before cutoff

    systemd-run --user --collect --unit=fit14-i3 --working-directory="$PWD" -p RuntimeMaxSec=414000 -p Nice=8 -p MemoryMax=5200M bash phase14/fitting/i3.sh

Lenovo fit14-pull-i3 collects every 15 minutes. Wait for both Dells before reporting. If the local queue finishes before i3, rerun the allocation audit with REQUIRE_ALL=1 before report.py.
