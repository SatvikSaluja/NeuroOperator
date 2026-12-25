# Can a readable neural state support a biological intervention?

[Precommitment](../docs/plans/phase8/PREREGISTRATION.md) · [Phase 7 audit](../AUDIT_PHASE7.md) · [Reviewer challenges](REVIEW.md) · [Extra checks](FINAL_CHECKS.md) · [Claim ledger](CLAIMS.md)

A linear decoder recovered the sodium gain from a trained GRU with mean test R² .797. An untrained GRU scored .998. The gain is already an input. Editing the trained state along the decoder direction failed to reproduce the simulator's sodium perturbation in every seed. This is evidence against using decodability alone to establish mechanism. It cannot rule out nonlinear representations or other intervention directions.

## Design and uncertainty

CPU experiments used three learned-model seeds (11, 29, 67), shared paired schedules, fixed settings, no selection and no GPU. Deterministic references are computed once per case. Unless specified, pairs below are **RMSE in mV / centered relative error**. The latter divides the L2 norm of each demeaned residual by that of its demeaned reference. We average traces, then seeds. Spike F1 uses one-to-one upward 0 mV crossings within ±1 ms. Both silent is undefined. Raw error differences use candidate minus control. Paired percentile intervals condition on the fitted models, resampling whole profiles or schedules 2,000 times. No multiplicity correction. Replicates vary training randomness, not the underlying distribution.

There are 15 nonreference cell arms, four additional paired contrasts (some repeat the same comparison), one post hoc first-latency arm, 25 threshold settings, 72 probe scores (8 targets × 3 controls including trained × 3 seeds), 66 feedback conditions (54 noncontrol contrasts), 36 cost contrasts, three resynchronization comparisons and 18 nonsolver gain contrasts against the solver (3 observations × 3 methods × 2 gains). These are related tests. Intervals are descriptive, not simultaneous. [Seed scores](cell_seeds.csv) · [Feedback seeds](feedback_seed.csv) · [Solver contrasts](cost_pairs.csv).

## Cell coverage and state

Each new synthetic profile changes four gains on a fixed HNN template. The 24 held-out L5 profiles each receive a step, ramp, noisy and synaptic-like drive. These are not new independent biological specimens. The [nested learning curve](coverage.csv) tests 4, 16, 32 and 64 profiles at 200 updates, 16 traces per minibatch. RMSE fell from 32.51 without adaptation to 15.34, 13.29, 13.37 and 13.79. Centered errors were 3.189, .881, .687, .666 and .729. None met both 10 mV and .90 F1. Fewer updates per example confound any estimate of an optimal data size.

[Regular or single-spike traces](patterns.csv) contributed 78.4% of adapted squared error, adapting 15.1%, bursts 5.3% and silent traces 1.2%. There were only five burst traces. [Apical voltage SD](regression.csv) was positively associated with RMSE after controlling for family and spike count (slopes .57–.75). Correlated excitability can explain this association.

| Change | Error | F1 | Paired change in mV [95% interval] |
|---|---:|---:|---:|
| 64-profile L5 adaptation vs frozen | 13.79 / .729 | .415 | −18.72 [−19.65, −17.83] |
| Auxiliary dendritic voltage vs adaptation | 12.48 / .635 | .540 | −1.31 [−1.70, −.91] |
| Type embedding vs untagged mixed training | 18.20 / .847 | .164 | −4.31 [−4.80, −3.79] |
| 48 vs 24 hidden units from scratch | 14.84 / .701 | .368 | −1.02 [−1.30, −.77] |
| Truncated vs full gradients from scratch | 15.85 / .914 | .109 | −.01 [−.29, .30] |
| 2 ms dendritic history vs adaptation | 7.97 / .425 | .806 | −5.82 [−6.47, −5.08] |
| 2 ms somatic history vs adaptation | 7.68 / .433 | .853 | −6.11 [−6.83, −5.28] |

[All interventions](interventions.csv) · [Additional pairs](cell_pairs.csv). The embedding helps relative to untagged pooling and still trails separate L5 fitting. The truncated arm carries hidden state while cutting gradients at 16 ms, so this tests credit assignment, not hard memory length. Histories are running means of the preceding four reference samples. Dendritic history cleared the required 25% reduction but lost to somatic history by .286 [.123, .451] mV. The joint criterion failed. The 25% reduction alone was not refuted. Both inputs require reference observations at inference.

### Timing and state edits

Smoothed crossing supervision improved adaptation to 12.76 / .676, F1 .501. Adding count error worsened it to 14.09 / .696, F1 .440. A separate [first-crossing loss](latency_pair.csv) scored 14.21 / .712, F1 .426, a +.42 mV change [.06, .73] vs adaptation. Its hazard surrogate uses voltage relative to threshold. The [true crossing oracle](interventions.csv) scored 6.51 / .372, F1 .858. This is an information-rich diagnostic, not a strict bound on error due to spike prediction alone. At 102% of estimated firing onset, adapted F1 was .042 versus .722 for the oracle. [All threshold intervals](onset.csv). Large relative errors just below threshold reflect a small denominator.

Ridge probes use all training time points, training-only standardization and independent test profiles. Calcium is a proxy for adaptation. Conductance is the effective synaptic state, not a molecular gating measurement. Adapted vs random R² was .903 vs .550 for calcium and .752 vs .351 for elapsed time. Random features actually scored higher for both receptor conductances. All four gains enter as constant inputs. [Full probe results](probes.csv).

For a +.05 sodium gain, we edited the hidden state at 16 ms with a minimum-length change along the fitted readout, retaining baseline inputs. The simulator comparison changes sodium from the start. The [delta cosines](edits.csv) were −.071, .033 and −.020. RMSE exceeded the zero-change baseline by .033, .010 and .061 mV. [Directly changing the input](edit_control.csv) from the start or at 16 ms also failed. Only the former matches the simulator intervention time. These tests concern a specific readout and perturbation. Small true changes make relative delta errors unstable.

## Feedback and drift

The [forecast](../docs/plans/phase8/PREREGISTRATION.md) of 3.5× [3,4] used prior results. We shifted the first predicted outgoing spike by .5 ms, leaving its source trajectory unchanged until feedback. We fit the geometric growth factor of binned event disagreement, including an offset of .01 to avoid log zero. This is a finite perturbation statistic, not a spectral radius. [Pooled event-rank shifts](gain.csv) use right-censoring at 64 ms and do not preserve cell identity.

The base circuit crossed one at 3.44× and missed the accuracy gate at 3×, in the predicted range. Across 12 schedules per condition, [first failures](boundary.csv) were 3.5× at degree two, 4× at degree eight, 3× at both alternate delays and 5× vs 3× for fewer vs more reciprocal pairs. Low degree shifted in the wrong direction. Both delay variants and the penalty model failed without an observed gain crossing. Topology changes also alter realized inputs. The 2/4/8 ms [bin sensitivity](bins.csv) gave ≤1, 3.44 and 2.67 respectively. At 4 ms only 78.75% of bootstraps crossed by 5×, below the 80% rule. No robust critical coupling.

Matched teacher forcing, jitter, detached rollout and a one-bin delay consistency penalty all first failed at 3×. The penalty is a finite-change proxy for gain. It did not move the boundary. The cross-topology RMSE contrasts were corrected in 4315589 to use each topology's own simulator target. Earlier contrasts in 7e44f8c used the changed reference for both predictions. The absolute errors and crossings were unaffected.

[Continuous rollouts](drift.csv) first exceeded 10 mV in the 64–96 ms window after training on 64 ms. Removing neighborhoods of the worst 5% of reference spikes reduced 16.54 / 1.166 to 15.74 / 1.224. Extra spikes outside those windows remain. [Solver history replay](sync.csv) every 32 ms reduced whole-trace error from 16.29 / .691 to 15.71 / .665 (−.58 mV [−.73, −.43]). At 64 and 128 ms intervals included zero. Replay reconstructs GRU state using true prior spikes and conductance tails, not an exact conversion of solver state into GRU state. The full solver was charged plus replay. Every synchronized variant was slower than the solver alone.

## Scaling and inverse inference

![Accuracy and one-thread inference cost](cost.png)

Six new schedules per size, alternating 1× and 4×. Warm serial CPU calls include input packing, exclude file reads and construction. Labels 10/20/40/80 denote fixed steps/ms, not adaptive tolerances. The 80-step result is the comparison target by construction. The direct model was trained at 16 cells and reused across sizes. [Raw cost and break-even counts](cost.csv) use Phase 6 training and generation time divided by per-call savings, rounded up. Zero means no setup charge. The hybrid conservatively charges three full setups, including duplicated generation. The alarm uses the Phase 7 calibration cutoff, runs all three seeds and switches to the 40-step solver. Hybrid rows rotate the returned seed when no alarm occurs.

At 128 cells, the composed mean was 10.06 / .414 at 49.8 ms in the first run. The 10-step solver scored 12.36 / .509 at 341 ms, the 20-step solver 7.88 / .326 at 638 ms. The direct model scored 13.86 / .569 and the hybrid 6.07 / .249. The [interleaved repeat](reclock.csv) retained the composed advantage over 10 steps/ms, with break-even between 1,894 and 2,436 calls. This is not a universal speedup. The hybrid cost 747 ms warm at 128 cells and 936 ms amortized at 10,000 uses. At 16 cells the 20-step solver beat the composed model in both dimensions at 10,000 uses. Initial runs shared the CPU with other workloads.

Six new 16-cell schedules have two shared receptor gains, known remaining parameters, 2 mV Gaussian noise and 2 ms sampling. E and I refer to observed cell populations. With both, absolute E/I errors were .090/.073 at the prior center, .028/.046 for solver grid, .040/.064 for composed grid and .028/.051 after 30 Adam iterations with hard forward spikes and surrogate backward gradients. [All estimates](inverse.csv) · [Paired contrasts](recover.csv). Refined minus solver gain differences included zero. Replay error was 3.05 / .126 vs solver grid 2.54 / .103. Refinement chooses the smallest observation loss along each path. The simulator comparator uses the same initial grid but no continuous refinement.

The 5×5 independent Gaussian posterior collapsed to a single grid point in the joint observation test. Zero discrete width is not calibrated certainty. [Local finite differences](sensitivity.csv) at truth imply average solver widths .0059 and .0085 under a locally linear model, far below the .075 grid step. Surrogate Jacobian cosines averaged .446 and .395. Noise, spike discreteness and local linearization limit these widths. E-only observations had lower solver gain errors than I-only in these six cases. Joint observation doubles the measurement budget. There is no demonstrated improvement in inhibitory recovery over the numerical baseline or the earlier, different dipole task.

## Human recordings

The negative result stands. No human refit. Frozen RMSE / centered error was 3.38 / 1.43 at negative steps and 24.64 / 2.91 above 200 pA. The simulator's positive step generator allows up to 1.6 nA, so the observed 210–490 pA steps are inside that nominal amplitude envelope. Negative steps are outside that step family. Above 200 pA, 87 model crossings occurred between −8 and +8 ms versus none recorded. From 40–56 ms, the model produced two vs 20 recorded. Both L2 and L3 groups showed excess frozen spikes. Layer labels are not paired morphology measurements. [Strata](outside.csv) · [Native recount](native.csv). The native 56 ms count matched all 38 sampled crossings in aggregate. Full steps contained 536. No forecast after 56 ms was tested. These are diagnostics of mismatch, not evidence for a unique cause.

## Reproduction

Use a full git checkout containing f5cc3ff, Linux, Python 3.12, curl, git, unzip and the repository dependencies. From the root after `bash install.sh` run

```bash
bash phase8/run.sh
```

The runner clones the local history into an ignored folder, checks out Phase 7, downloads the pinned Allen recordings, verifies Phase 7 and stages the Phase 8 code inside the replay workspace. It uses [support.zip](support.zip) for the frozen direct model, 64 synthetic adaptation graphs and setup times. These are Phase 6 inputs. Two Python environments can be supplied with ML and SIM. Set H5PY_PATH for an external h5py installation. The machine here ran CPU PyTorch with a CUDA-enabled build. The installer uses a CPU build. Exact reproduction elsewhere is unverified.

Outputs go to phase8/cache/fresh/phase7/cache/repro/phase8. Resume with the same command. After the audit passes, `bash phase8/run.sh --resume-audit` skips rebuilding Phase 7 and verifies its hashes. Create phase8/STOP to interrupt between stages. Keep the cache only for runs with identical code and settings. Repeated summaries reuse cached predictions, checkpoints, and timing records. To measure new times use a new checkout. The script compares numeric results with tolerance 1e-5 and excludes timing-dependent columns. Time budgets apply to each stage, and new stages stop when the overall budget is reached.

On Dec 23 a fresh Phase 7 clone matched its archive. The Phase 8 experiments were run in the original workspace. An additional replay in the clone resumed from copies of Phase 8 binary checkpoints and arrays and matched 13,838 non-timing fields. It tested restoration and recomputation. An end-to-end Phase 8 rebuild from empty caches was not performed. An initial training launch found L2 generation unfinished. The resumed workflow completes simulation before dependent fitting. The early adversarial checks cover the first five objections. No unattended later review is scheduled.

## Matched follow-up after audit recheck

[Protocol f41aa97](../docs/plans/phase8/MATCHED_PLAN.md). These exploratory tests reuse the locked profiles. All three new fits per arm use 200 updates with the original budget. The follow-up adds two context, two loss, two sodium-intervention and sixteen probe contrasts. Paired 95% intervals resample profiles with seeds averaged first. F1 uses ±1 ms.

**Memory.** The original truncation experiment preserved recurrent state. Resetting that state every 16 ms during both training and testing increased adapted-model RMSE from 13.79 to 16.92 mV (centered relative .729 to .985). In the scratch control, gradient horizon was 16 ms in both conditions. Retaining state reduced RMSE from 17.44 to 15.85 mV, a benefit of 1.58 [1.27, 1.89] mV. Centered relative error changed from .972 to .914, with an interval for the difference spanning zero. External conductance histories continued across resets. This isolates the benefit of recurrent memory under these fitting conditions. [Scores](context.csv) · [Contrasts](context_pairs.csv).

**Loss.** Adding smooth spike-count error to the explicit first-passage latency objective produced 14.25 mV / .753, F1 .453. Compared with first-passage latency alone, the difference was +.04 [−.38, +.46] mV. Compared with waveform loss alone, it was +.46 [+.04, +.87] mV. The joint objective did not meet the RMSE benefit rule. [Scores](joint.csv) · [Contrasts](joint_pairs.csv).

**Intervention time.** A fresh paired simulator replay applied the +.05 somatic sodium gain precisely after 640 integration steps (16 ms). Each of 96 unchanged traces matched its stored target within 1e−6 mV and each edited prefix was identical. In the final 48 ms, predicting zero change scored 2.895 mV / 1.000 on the voltage difference. The hidden edit scored 2.933 mV / 1.745, worse by .038 [.028, .049] mV. Clamping the parameter input scored 3.328 mV / 4.797, worse by .434 [.311, .598] mV. All change targets were nonconstant. Edited-state response cosines ranged from −.066 to .026. The effect against zero is small but its direction is consistent. This removes the start-time mismatch from the original test. It does not prove that every possible hidden intervention must fail. [Scores](switch.csv) · [Contrasts](switch_pairs.csv).

**Probes.** Relative to random features, adaptation improved R² for elapsed time by .401 [.352, .462] and the calcium proxy by .353 [.326, .392]. Sodium readout R² declined by .201 [.165, .308]. Direct input access makes decoding gain a particularly weak mechanistic test. [All paired probe intervals](probe_pairs.csv).

The later matched-control verification regenerated the sodium switch traces in the clone and reused neural checkpoints. The combined comparison matched [14,164 non-timing fields](verification.txt). This remains a cached Phase 8 check.
