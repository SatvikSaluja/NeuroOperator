# Where cortical surrogates fail

[Protocol](docs/plans/phase7/PLAN.md) · [Reproduction](phase7/README.md) · [Outside data](phase7/fitted-ci.csv)

Each case below identifies a row or group in a reproducible table. Run `bash phase7/run.sh` for the complete replay. Voltage pairs are **mean per-trace RMSE in mV / mean per-trace centered relative error**. Each trace is centered on its own temporal mean. F1 matches upward 0 mV crossings once each within ±1 ms. Empty pairs have undefined F1. The alarm endpoint is mean RMSE above 10 mV, regardless of F1. The fault map is exploratory. Reused Phase 6 results are retrospective, even when rescored under a new protocol.

## 1. Excitatory cell type

- **Case.** [Frozen L5 vs L2](phase7/layer.csv), same 32 gain vectors and four inputs each. Only the simulator template changes.
- **Size.** L5 scored 32.27 / 2.681 versus L2 8.51 / 0.413. Eight burst traces (any interspike interval ≤10 ms) scored 33.62 / 1.279, 100 other firing traces 35.03 / 1.428 and 20 silent traces 17.91 / 9.505.
- **Hypothesis.** Dendritic calcium bursts dominate the mismatch.
- **Falsifier.** [32 fresh L5 configurations with varied dendritic lengths](phase7/calcium.csv). Removing dendritic ca and cat conductances eliminated all five burst traces. Error changed from 32.29 / 2.993 to 32.48 / 3.233. The estimated reduction was −0.60% (95% paired interval −2.18% to +0.90%). This fails the prespecified 50% criterion. Other dendritic mechanisms remain possible.
- **Fix.** Fine-tuning on 64 L5 configurations reduced error to 12.95 / 0.627 on held-out L5 gains, but L2 rose to 29.98 / 1.104. These are variations of templates, not independent biological cells. The calcium intervention changed the reference and was diagnostic only.

## 2. Strong recurrent coupling

- **Case.** [1.0frozen vs 4.0frozen](phase7/feedback.csv), 64 identical sparse 16-cell schedules, four incoming edges per neuron.
- **Size.** 5.64 / 0.231 became 11.31 / 0.469. F1 fell from .966 to .850. In 24 separate 4× replays, degree 2/4/8 gave 10.72 / .43, 10.49 / .44 and 9.50 / .41 at fixed total weight. Delays 1/2/4 ms gave 10.74 / .45, 10.49 / .44 and 11.36 / .48.
- **Hypothesis.** More short feedback loops amplify mistakes.
- **Falsifier.** [Reciprocal edge pairs](phase7/loops.csv) increased from 1.71 to 33.63 on average across degrees, yet error fell. Within degree four, Spearman rho was −.26 at 4×. This challenges simple loop counts. Degree, individual weight and connectivity covary. Longer loops were not counted.
- **Fix.** At 4×, mixed training scored 11.15 / .46, event jitter 11.42 / .47 and self-feedback 11.85 / .49. None restored the original range. [Independent confirmation](phase6/stress-v2/paired.csv) did not establish a mixed-training advantage.

## 3. Horizon

- **Case.** [weak-continuous](phase7/drift.csv). Run 256 ms continuously after training on 64 ms. Repeat the clock feature and supply fresh stimulation blocks.
- **Size.** Successive 64 ms windows scored 5.75 / .238, 17.72 / .856, 16.88 / .857 and 17.29 / .888. The first 16 ms bin above 10 mV was 64–80 ms (11.02 / 1.204). At 4× the first 64 ms already failed.
- **Hypothesis.** Stale hidden state causes drift.
- **Falsifier.** Clear recurrent and synaptic history every 64 ms while the reference continues. A stale-state explanation predicts improvement.
- **Fix.** Full reset worsened the last window to 19.21 / .983. It also discards useful state. The clock reset, stimulus transitions and elapsed time remain confounded.

## 4. Threshold

- **Case.** [16 E profiles](phase7/threshold.csv) with a 50 ms step at a fraction of the first sampled firing current estimated by bisection.
- **Size.** Frozen F1 at 65%, 98%, 102% and 150% was 0, 0, .021 and 1. Corresponding errors were 2.88 / 1.723, 19.33 / 8.312, 27.01 / 1.352 and 4.13 / .201. Below onset F1 reflects false positives. It is undefined when both sides are silent.
- **Hypothesis.** A small error in onset current accounts for the entire failure.
- **Falsifier.** At 102% each frozen seed got the total count right but mean absolute first-spike latency error was 4.96 ms. Timing also matters.
- **Fix.** Targeted acquisition at 102% gave 13.50 / .673 versus random acquisition 16.37 / .817, but F1 was .226 versus .262. The two acquisition arms share a budget. The longer-trained frozen model is a separate reference.

## 5. Missing spikes, shifts and waveform shape

- **Case.** [4.0frozen partition](phase7/partition.csv) of summed squared voltage residuals, pooled across seeds.
- **Size.** Missed spikes account for 44.4% of energy in their neighborhoods, extra spikes 26.0%, matched shifts 17.7%, aligned spikes 3.6% and background 8.2%. At 1× the unmatched share was 46.0%.
- **Hypothesis.** Most error is a small temporal shift.
- **Falsifier.** Allocate ±2 ms neighborhoods in the order above, once per sample. Unmatched neighborhoods dominate. A shift beyond the matching window can appear as missing plus extra. Aligned and background residuals are waveform proxies, not pure causal components.
- **Fix.** [True incoming spikes](phase7/feedback.csv) reduced 4× error to 5.16 / .212 from 11.31 / .469. This requires reference outputs and cannot be used for prediction.

## 6. Voltage offsets

- **Case.** Compare mV, center_mV, raw_relative and relative in [feedback](phase7/feedback.csv), [layer](phase7/layer.csv) and [drift](phase7/drift.csv).
- **Size.** At 1×, RMSE 5.64 → 5.62 mV and relative .090 → .231. At 4×, 11.31 → 11.26 and .181 → .469. Frozen L5, 32.27 → 32.06 and .530 → 2.681. Final 1× window, 17.29 → 17.12 and .265 → .888.
- **Hypothesis.** A constant bias explains the apparent failure.
- **Falsifier.** Subtract the best constant per trace using the reference. A large improvement would support this explanation.
- **Fix.** Even this oracle correction saves little on these simulations. On [human fine-tuning](phase7/fitted-ci.csv) it changes 4.60 to 2.86 mV. Centering also removes resting voltage from the denominator, making relative errors large on quiet traces. A temporal mean is not a measured resting potential.

## 7. Parameter extrapolation

- **Case.** [Signed gain sweep](phase7/range.csv) on 24 fixed sparse schedules. Move all four gains to their selected signed radius from unity.
- **Size.** At the 15% training edge, 5.85 / .240. At radii 20%, 25%, 30%, errors reached 9.07 / .366, 10.78 / .431 and 11.56 / .467.
- **Hypothesis.** Extrapolating the parameter encoder causes the failure.
- **Falsifier.** Clamp gains to the training box for prediction while keeping the original references.
- **Fix.** [Clipping](phase7/distance.png) worsened 30% to 15.81 / .647. It changes event scaling too. This is joint extrapolation, with no attribution to individual channels.

## 8. Input family

- **Case.** [Four drives per synthetic L5 configuration](phase7/layer.csv). Synaptic-like inputs include a reduced current step and exogenous conductance events.
- **Size.** Frozen step, ramp, noisy and synaptic-like errors were 30.01 / 4.420, 29.00 / 2.564, 34.69 / 2.298 and 35.36 / 1.443.
- **Hypothesis.** Irregular drives are uniformly harder.
- **Falsifier.** Compare the same gain profiles using both errors. Synaptic-like inputs had the highest absolute and lowest relative error. Drive energy and firing regime differ.
- **Fix.** L5 adaptation across all four families produced 11.78 / .652, 11.24 / .624, 13.85 / .631 and 14.92 / .602. No family met the 10 mV target.

## 9. Resolution transfer

- **Case.** [Separate dipole benchmark](phase7/grid.csv), 64 schedules per grid, training at 40 and 160 steps/ms. Output sampling stays at 1 ms. Each grid has its own reference.
- **Size.** Clock CNN RMSE in native dipole units / centered relative error at 40, 80, 160 and 320 steps/ms was 1.017e−4 / .05162, 2.839e−5 / .01399, 6.455e−6 / .00296 and 3.761e−6 / .00167.
- **Hypothesis.** Missing step-size information limits learned correction.
- **Falsifier.** Withhold the clock at fixed architecture. At 320 the blind model scored 2.094e−5 / .01006, consistent with the hypothesis.
- **Fix.** The clock helped but numerical F20Scaled still won at every grid, including 1.216e−6 / .000571 at 320. This does not establish voltage resolution transfer.

## 10. Reliability

- **Case.** [Calibration](phase7/calibration.csv) used 32 schedules at five gains. The score is RMS deviation across three checkpoints, available after prediction. Cutoff 4.136 mV caught 21/23 calibration failures.
- **Size.** It caught 28/33 strong-coupling failures (17 false alarms), 53/124 frozen L5 failures, 20/24 late-window failures, 16/16 at 102% onset and 16/16 at 30% gain displacement. It missed 27/32 frozen L5 synaptic failures. [Subgroups](phase7/subgroups.csv) show all 33 large 4× errors had ≥50% unmatched energy. The human screen missed 17/17 fine-tuned and 16/16 scratch failures, pooling sweeps for this diagnostic.
- **Hypothesis.** Shared bias makes the ensemble confidently wrong.
- **Falsifier.** Check detection across shifted settings with the cutoff locked. The sharp drop on human data supports a blind spot, but cannot isolate shared bias from signal scale or aggregation.
- **Fix.** Flagging every prediction catches every failure but falsely flags 212/229 fine-tuned human sweeps. The locked detector avoids those false alarms and misses all failures. [Separate grid calibration](phase7/grid-risk.csv) caught 16/21 clock failures at 40 and 0/4 at 80 steps/ms. No deployment guarantee follows.

## Phase 8 follow-up

[Audit of the ten original cases](AUDIT_PHASE7.md) · [Protocols](docs/plans/phase8/PREREGISTRATION.md) · [Full results](phase8/README.md)

| Earlier fault | Later check |
|---|---|
| Cell type and input family | [L5 adaptation](phase8/coverage.csv) reduced RMSE but no tested profile count reached both targets. [History controls](phase8/cell_pairs.csv) favored somatic over dendritic observations. [Human stratification](phase8/outside.csv) localized much of the frozen mismatch to early firing at higher currents. |
| Strong coupling | [Alternative time bins](phase8/bins.csv) rejected a stable critical gain. [Three attempted fixes](phase8/boundary.csv) left the first failure at 3×. |
| Drift | [Removing large events](phase8/drift.csv) left the first failing window at 64–96 ms. [Periodic replay](phase8/sync.csv) every 32 ms helped modestly and cost more than the solver. |
| Threshold and spike timing | [Onset sweep](phase8/onset.csv) shows low F1 close to threshold even after L5 adaptation. [First-latency supervision](phase8/latency_pair.csv) worsened waveform RMSE. |
| Offsets, extrapolation and resolution | Phase 7 results reproduced. No new claims of broader transfer. |
| Uncertainty | [Triggered fallback](phase8/cost.csv) improved average accuracy at a cost. The [inverse grid](phase8/recover.csv) understated uncertainty relative to [local sensitivity widths](phase8/sensitivity.csv). |
| New failure of mechanistic interpretation | In [the sodium edit](phase8/edits.csv), predicting no change beat editing the probe direction. A directly supplied parameter is decodable in [random features](phase8/probes.csv). The intervention also failed when [the true input was changed](phase8/edit_control.csv). |

### Matched controls for memory and intervention timing

[Holding gradient length fixed](phase8/context_pairs.csv), carrying recurrent state improved raw error by 1.58 mV, while the relative-error interval included zero. [Adding count loss](phase8/joint_pairs.csv) to first-passage supervision showed no clear RMSE improvement. The [time-matched edit](phase8/switch_pairs.csv) still failed against predicting no sodium response. [Protocol and interpretation](phase8/README.md#matched-follow-up-after-audit-recheck).
