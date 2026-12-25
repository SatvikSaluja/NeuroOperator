# Integrity audit • 23 December 2026

Base [f8b8681](https://github.com/SatvikSaluja/NeuroOperator/tree/f8b8681). Retrospective [plan](../docs/plans/integrity/PLAN.md) committed in ae87ccb. No model, threshold or stopping point selected. The checks found no exact train–test duplication or evidence of target leakage in the tested Phase 9 predictions. They cannot rule out every form of dependence.

## What was verified

| Question | Evidence and scope |
|---|---|
| Could training and evaluation share the same case? | [Historical](historical.csv) covers 95 pairwise comparisons of selected Phase 1–5 pools. No common complete parameter rows. Phases 1–2 intentionally reuse one event seed per fixed-randomness study. [Phase 5](queue.csv) matches all 11,232 scheduled parameter rows to stored 40-step/ms base runs. This verifies the parameter mapping only. |
| Did earlier pretraining reuse the L5 tests? | [55 cohort comparisons](cell.csv) span Phase 6 original cell training/validation/calibration/test, 1,536 coupled pretraining trajectories, original L5 train/test, memory replication, expanded train and two later tests. The excitatory pretraining path uses simulator-derived incoming events in training. We compared those effective inputs. No matching full gain vector, drive array, joint input or response across these cohorts. [Code](splits.py) also regenerates the inputs for all 888 L5 profiles. |
| Can a target or future stimulus alter a frozen prediction? | [Model checks](models.csv) reproduce the archived predictions exactly across 12 seed/cohort conditions. Masking target arguments and swapping voltage in the outside-data wrapper left predictions unchanged on the checked synthetic batches. Changing every input channel after bin 16, 32, 64, 96 or 127 changed subsequent predictions and left each preceding prefix unchanged. [Code](models.py) |
| Does the reported optimization gain reproduce? | [Replay log](verification.txt). Regenerated the additional simulation cohorts and repeated both schedules in an initially empty replay directory starting at 2,400 updates. All six final state dictionaries matched exactly, as did the tables except runtime. Verified the [resume path](../phase9/replay.sh) and [weight checks](check_replay.py). Same machine, installed simulator and numerical environment. Original pretraining and 2,400-update inputs restored from archives. |
| Does real-data scoring depend on duplicated windows? | [Source audit](recordings.csv) checks donor IDs against Phase 7, initial Allen selection, file hashes, DANDI file subjects and sweep pairing. All 3,028 current–voltage windows were distinct. No overlapping calibration and evaluation currents after rounding to .01 pA. [Code](recordings.py). The cell-specific interpolation task intentionally uses other responses from the same cell. |
| Do the numbers reproduce independently? | Rechecked [Phase 7](../phase8/audit.csv) from its pinned clone, 25,735 fields with zero discrepancies. Independently scored 135 synthetic and 9,360 external metrics. All 18 [external CSV hashes](../phase9/external.sha256) matched after re-extraction from cached NWBs. [Checks](verification.txt) |

## Risks addressed

- The external runner could overwrite archived results. It now computes tables in a separate workspace and compares their hashes. Model archives and source manifests are checked before running. The shared download cache remains local.
- Voltage was passed to a wrapper serving several methods. The [frozen model interface](../phase9/evaluate.py) now takes current and weights only. The rest and offset controls still intentionally use prestimulus voltage. Their post-onset comparisons avoid scoring the shared segment.
- Duplicate sweep IDs, unexpected DANDI subjects and mismatched clocks now stop extraction. One flat Allen noise window in specimen 613333217 remains in RMSE. Its relative error is undefined. The scorer handles zero denominators explicitly. [Negative controls](regressions.py) cover silent traces, boundary spikes, tolerance, one-to-one assignment and masked targets.

## Limits that remain

1. All 1,505 DANDI windows lack usable clock origins. Matching sweep numbers and rates cannot establish absolute alignment. Unit interpretation is also uncertain. These two groups remain exploratory.
2. The Phase 7 corrected extraction reused test donors. The later Phase 9 transfer and resolution follow-ups reused the outside cohort after seeing primary outcomes. The prespecified primary benchmark used the frozen 2,400-update checkpoints. The follow-ups are exploratory. Git chronology cannot establish that no person viewed an outcome.
3. Historical checks cover selected forward cohorts. They do not certify every inverse grid, perturbation pair, optimizer trial or earlier paper claim. Fixed seeds, related drive families and repeated templates create dependencies that exact-match tests cannot detect.
4. The synthetic results test parameters within one morphology. The intervals resample profiles conditional on three seeds. Repeated trials are not independent cell donors. The project has no demonstrated biological transfer advantage.

## Reproduction

From the repository root after installation, use `bash phase9/replay.sh` and `bash phase9/external.sh` for the main reruns. Use `bash integrity/run.sh` on the original local archive for cross-phase checks. It needs the historical caches, original Allen metadata, Phase 7 clone, local model files and Python with h5py. Set H5PY_PATH if installed separately. The [table checks](gates.py) can also be run against the committed CSVs with standard Python. The existing experiment deadline and battery controls remain in effect.
