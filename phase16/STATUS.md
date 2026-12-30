# Scope of Phase 16

The request listed priorities 1–8 and 9A–9B. This is a progress checklist. A queued experiment has no result until its complete output passes validation.

| Question | Evidence and remaining limits |
|---|---|
| 1. Can adaptation help? | [Exact single and pair ceilings](ceiling.py) test opportunity at a known center. [Closed-loop HH](FEEDBACK_PLAN.md) isolates response feedback from covariate dependence. No evidence yet that a response-dependent policy generalizes across simulators. |
| 2. Does it improve inference? | [Nonlinear solvers](nonlinear.py) on the small HH pilot. The larger HH experiment fixes TRF within each comparison. The [direct HNN test](HNN_FEEDBACK_PLAN.md) queues after the library and preceding local jobs. Other systems retain local estimates. |
| 3. Can a policy allocate effort? | [Action audit](action_audit.csv) and [fresh feasibility test](RESERVE_PLAN.md). Costs are abstract. Refreshing the original information is not relinearization at the new estimate. |
| 4. What is guaranteed? | [Conditional and marginal precision, perturbations and recovery](theory.md). No general conversion of information regret to parameter risk. |
| 5. Do derivatives explain decisions? | [Profile-disjoint diagnostics](incremental.csv) and [within-10% waveform matching](rank.py). Observational comparison. No causal effect established. |
| 6. Why the weak-direction concentration? | [Matched historical controls](factor.csv), plus [nonlinear shuffled extension](FACTORIAL_PLAN.md). New subset fits do not rerun the full historical optimizer. |
| 7. Published references | [Matched source-location task](reference_pairs.csv). Smaller DAD training failed. Step-DAD withheld. JADAI uses released weights, without training-cost parity or cortical transfer. |
| 8. Verification | [Per-profile comparisons](audit16.py). 128 calibration draws. [Projected bounds](CERT_PLAN.md) use one frozen scoring rule. Shift and early stopping failures remain reportable. |
| 9A. Horizon | [Recorded failures](horizon.csv) and [continuous extension](CONTINUOUS_PLAN.md). [Clock and bandwidth](BAND_PLAN.md) are separate factors. Only four reused evaluation profiles. |
| 9B. Outside data | [Mouse donor audit](mouse_audit.csv). Negative result for response-based acquisition, fixed optimizer limits, no sealed human assets. |

Use `bash phase16/status.sh remote` for live worker and checkpoint counts, `bash phase16/resume.sh distributed` on the provisioned coordinator for recovery. The two Dell AC monitors resume on charge while WSL remains alive. A host restart can require restoring WSL networking. The aggregate HNN stages require 384 distinct complete profiles. The continuous training panel needs 256 native-grid files followed by nine trained weights. The nonlinear factorial needs 416 profile and subset checkpoints. Only the fixed reference pilot was gated for Step-DAD. All scientific conclusions are limited to their recorded cohorts.

## Checking committed results without the cluster

Run `bash phase16/verify_archive.sh` from Git with Python 3, NumPy and pandas installed. Set PYTHON to an absolute interpreter path for a virtual environment. This extracts only the tracked Phase 16 directory into a temporary directory. It independently recomputes paired intervals and checks recorded decisions. It does not repeat simulation, recover unsaved raw traces, or verify Allen network provenance. Optional studies are checked only when their complete comparison tables are present. Use `python3 phase16/decision_figure.py` with matplotlib to render the figure.

## Verification snapshot

The clean archive check passed at commit `403cd3b` for the HH feedback, reserve, mouse, three certificate tables, continuous and frequency controls, and the completed 416-checkpoint masked factorial. A [cross-host replay](portability.py) matched all [36 comparisons](portability.csv) on the three predefined development profiles. This checks a small sample of voltages and central derivatives. It does not establish portability for every profile. The larger HNN panel was still collecting when these checks ran. The [closed-loop task](hnn_feedback.py) starts only after the complete 384-profile library and local dependencies. Its [test fixture](test_hnn_feedback.py) uses synthetic linear arrays, not held-out neuron responses.
