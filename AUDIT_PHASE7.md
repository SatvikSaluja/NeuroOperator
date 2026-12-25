# Phase 7 audit • 23 December 2026

Target [f5cc3ff](https://github.com/SatvikSaluja/NeuroOperator/tree/f5cc3ff). [Criteria](docs/plans/phase8/AUDIT_PLAN.md) were committed as 582452f before the checks. The audit covers the Phase 7 tables and conclusions. It does not recertify earlier solver speed claims or validate the simulator's biology.

## Independent computation

[Audit code](phase8/audit.py) imports no project model, simulator, scoring or data-loading modules. It reads the arrays directly, finds the final pulse edges independently, reconstructs spike matches, error partitions, alarm counts and paired intervals and computes the threshold and calcium forecasts from saved tensors with explicit GRU gates. It reconstructs the grid predictions by convolving with the stored kernels. All 3,438 rows of 22 tables were checked, comprising 25,735 comparisons excluding lookup keys. There were **zero numerical discrepancies** within absolute and relative tolerance 1e-5. [Per-table counts](phase8/audit.csv) · [Mismatch list](phase8/mismatches.json). The audit uses the same statistical definitions, including the Hungarian assignment and bootstrap RNG. Confidence intervals condition on fixed fitted weights. Agreement does not make underpowered effects significant.

## Human recordings

[Specimen-level provenance](phase8/provenance.csv) gives every cell, donor, original download date, NWB version, direct Allen file URL and SHA-256. All 16 original timestamps match 2026-12-23 UTC, all are NWB-1.0.5. The [Allen metadata query](phase7/sources.json) and all 16 file downloads matched their original hashes on refetch. Each file ID maps back to a human spiny L2/3 record. Reconstructing the sorted first-cell-per-donor rule after excluding the prior donor reproduces the IDs. The first eight cells contributed 212 long squares and the next eight 229. There is no cell or donor overlap. Noise results use 39 windows from six test cells. There are no reference spikes in those windows. Dates are local file records, not server attestations.

**Budget audit.** Commit 9eefe58 fixed the split rule, 300 Adam updates, learning rate .002, minibatch 16, clip 1, seeds, baselines and evaluation before the initial scores. Commit 0e33061 specified GLM taps, regularization and cell aggregation. The frozen scores followed in af7dfc3. The [training function](phase7/common.py) uses fitting examples only, without validation or early stopping. The [baselines](phase7/real.py) take GLM coefficients, voltage readout and LIF rest from fitting cells only. There was no hyperparameter search for any model. Both GRUs received the same minibatches and updates. **There was no equal-compute comparison** against the GLM (one converged L-BFGS fit) or LIF (fixed constants). Pretraining adds prior exposure. Three adaptation seeds share one pretrained initialization. The frozen and LIF rows are single runs.

**Limits on blinding.** No test-dependent hyperparameter or checkpoint choice was found in code or git. The test arrays were loaded before fitting. Git cannot prove that nobody viewed a trace. The initial run omitted 15 steps because 50 pA also occurred in the brief test pulse. The full-plateau correction was locked in 4c0266e after prior scoring. All 441 steps were recovered without changing donors or budgets. The corrected scores are exploratory. Replaying the same donor set is not independent external validation. Small denominators inflate centered relative error in quiet cells. Zero spike F1 is averaged over seven eligible donors for each fitted GRU, not eight.

## Fault cases

Each row names the minimal score group. Reproduction reuses the frozen Phase 6 weights and synthetic inputs shipped in Phase 7. It tests evaluation, not generation of the entire archive.

| Fault | Table and case | Interpretation limit |
|---|---|---|
| L5 | layer frozen-L5, calcium frozen-off | Variants of a template, no new human cell class |
| Coupling | feedback 4.0frozen, loops base-4 | Reciprocal edges only, observational topology correlations |
| Drift | drift weak-continuous-16ms-64 | Stimulus, clock and state history confounded |
| Threshold | threshold frozen102 | Finite-duration sampled threshold |
| Spike errors | partition 4.0frozen | Time-neighborhood attribution only |
| Offset | feedback 1.0frozen center_mV | Center uses the target mean |
| Extrapolation | range clip30 | Joint gain corners |
| Inputs | layer tune-synaptic | Energy and firing vary with drive |
| Grid | grid 320 clock | Grid-relative dipole, not cellular voltage |
| Alarms | subgroups Allen-tune | Per-sweep detector, donor-weighted accuracy reported separately |

**Replay verdict.** A new local clone at f5cc3ff with no simulation or human-data caches used the existing Python environments and compiled HNN mechanisms. All ten cases passed. All [22 tables and the cutoff](phase8/clone.csv) matched byte for byte. The [six neural fits](phase8/budgets.json) also reproduced every parameter exactly. See [checkpoint checks](phase8/check_sources.py) and [replay](phase8/replay7.sh). This is same-machine reproducibility. The GLM's fixed solver and LIF constants cannot support an assertion of equal training effort, and no hyperparameter search was attempted to establish optimal baseline performance. The human results concern one GRU family, not all operators.
