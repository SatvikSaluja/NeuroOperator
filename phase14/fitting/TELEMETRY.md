# Observational amendment • 2026-12-28 UTC
No intervention on existing fits. No new primary contrasts. Preserve protocol, budgets and splits. Measure every 10 s from installation until service completion or January 18 cutoff. Log UTC, host role, active fit locks, logical CPU and affinity, worker thread count, CPU time and concurrency, available CPU frequency and thermal interfaces. Missing physical telemetry stays missing. Preserve journal dispatch events when available and numeric output modification times. Audit finalized budget counters for every available record, including partial coverage. No retroactive inference of unobserved thread/core assignments.

Epochs per UTC service transitions and scheduling commits on December 28:
- 05:30 Lenovo resumed on 16 WSL CPUs, earlier search concurrent.
- 07:31 i5 three workers. 07:32 Lenovo cluster handover.
- 07:44 i3 one pool. 07:46 all hosts reallocated, i5 eight workers and i3 separate Adam stream.
- 07:51 i3 added secondary population pool. See DISTRIBUTED.md for exact ownership.
Use observed boundaries when available. Label restarts and mixed epochs. WSL virtual CPUs cannot establish physical P/E-core residency. Epoch and hardware may be aliased with task and method. Post-run method × epoch checks only within overlapping strata, exploratory, clustered by cell. No inference from empty strata. Do not treat this as randomized interleaving or compare pooled machine times. Equal solver count snapshots for ABC and hybrid are secondary, not equal total compute. Defer isolated scaling, replication and scheduler changes until completion and separate preregistration.
