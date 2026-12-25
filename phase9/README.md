# What improved, and where it stopped transferring

A smaller learning rate late in training improved both spike timing and voltage prediction on a synthetic L5 cell. The same training change did not reduce average step voltage RMSE in any of seven recorded groups. The external comparison is descriptive. It does not establish that the small increases are significant.

![External comparison and resolution audit](transfer.png)

## Synthetic test

[Locked before simulation](LONG.md). All arms start with the same three Phase 8 checkpoints. The test consists of 128 new gain profiles on a single morphological template, four drives each and 64 ms per trace. The 2,400-update baseline is re-evaluated here. The older 7.35 mV score used different test profiles.

| Updates and schedule | RMSE in mV | Centered relative L2 | Spike F1 ±1 ms |
|---|---:|---:|---:|
| 2,400 | 7.626 | .396 | .890 |
| 7,200 constant | 6.303 | .308 | .960 |
| 7,200 cosine | 3.502 | .187 | .983 |

At equal updates, cosine decay reduced RMSE by **2.80 mV** [2.57, 3.06], centered relative error by .121 [.104, .150] and increased F1 by .023 [.014, .033]. The nine paired comparisons have Bonferroni-adjusted intervals from 10,000 bootstrap draws over profiles, conditional on three seeds. The cosine seeds scored 3.45, 3.51 and 3.54 mV. Noisy currents remained hardest at 4.78 mV and .240 centered error. [Outcomes](long_scores.csv) · [Intervals](long_pairs.csv) · [Weights](cosine.pt)

## External challenge

All 70 selected files downloaded. [Allen Cell Types](https://celltypes.brain-map.org/) supplied 50 cells. Two mouse motor cortex collections supplied 12 and eight additional subjects respectively. See [Scala et al., DANDI 000008](https://doi.org/10.48324/dandi.000008/0.211014.0809) and [temperature-controlled DANDI 000035](https://doi.org/10.48324/dandi.000035/0.211014.0808). IDs, NWB versions, hashes and retrieval dates are in [cells](cells.csv), [primary sources](sources.json) and [additional sources](temperature.json). The two DANDI collections should not be counted as independent labs.

[Precommitted primary comparison](../docs/plans/phase9/PLAN.md) uses the original 2,400-update models with unit gains. No real training. The 7,200-update check was specified after seeing primary results and used the same recordings. Both use measured currents. The full 64 ms window includes 8 ms before onset. The rest comparator uses that prestimulus segment. Also see the 56 ms post-onset rows and rest-adjusted controls in [summary](summary.csv).

| Current steps | Cells | Primary mV | Centered relative L2 | Primary F1 | Cosine mV |
|---|---:|---:|---:|---:|---:|
| Allen human L2/3 spiny | 10 | 10.70 | 1.451 | .007 | 10.92 |
| Allen human L5 spiny | 10 | 15.01 | 1.153 | .000 | 15.02 |
| Allen mouse L2/3 spiny | 10 | 13.92 | 1.205 | .007 | 14.18 |
| Allen mouse L5 spiny | 10 | 14.54 | 1.166 | .000 | 14.64 |
| Allen mouse L5 aspiny | 10 | 14.13 | 1.158 | .036 | 14.44 |
| DANDI 000008 | 12 | 39.09 | 1.138 | .153 | 39.53 |
| DANDI 000035 | 8 | 31.83 | 1.245 | .162 | 32.31 |

None of the six primary groups passed both [paired error criteria](pairs.csv). A constant output has centered error 1 for nonconstant references. Relative error averages the norm of the centered residual divided by the centered reference norm per trace. Spike F1 pools within donor and seed using one-to-one ±1 ms matching at 0 mV, then averages available seeds and donors. All-silent pairs are undefined. Nine human L2/3 donors were evaluable for primary step F1.

The [sweep ledger](sweeps.csv) includes 2,699 long steps, 140 ramps and 189 noise trials. Another 1,841 stimuli were outside protocol. These are onset tests, not full waveform predictions over a second. Allen specimen 613333217, Sweep_58, has a flat zero Noise 1 window. It remains in RMSE but has undefined relative error. The shared scorer warns on its unused uncentered ratio. DANDI units conflict with raw ranges in the pilot, and sweep clocks lack usable origins. We matched sweep numbers and assumed raw mV/pA and synchronized starts. Interpret both collections as exploratory. Asset be2c98f1-49ca-49a0-80e9-41c204d94820 has an unusual mean voltage around −10 mV. It is retained.

## Diagnosing the gap

The network needed 380–410 pA to spike on the nominal [step grid](thresholds.csv) in the primary fits. The [diagnostic bins](diagnostics.csv) place 595–628 of 836 native Allen events below those thresholds, depending on seed. Excitability mismatch is plausible. This comparison cannot isolate morphology, channel density, resting conditions or protocol.

A separate [resolution audit](GRID.md) found only 42.3% of native mouse L5 aspiny crossings at 2 kHz for 0 mV, 58.6% for −10 mV and 74.1% for −20 mV. All three exceeded 95% at 8 kHz. This concerns label extraction from recorded waveforms. Increasing the model sampling rate has not been shown to fix prediction. [All rates](grid_summary.csv) · [Native-rate evaluation](sampling.csv)

A separate within-cell diagnostic interpolated recorded responses at held-out current levels. With all alternating calibration levels, Allen human L5 post-onset error fell from 14.51 mV / 1.000 for rest to 5.90 mV / .441. Spike F1 remained .072. Nine cells qualified. The [500 ms spike-count comparison](count_summary.csv) gave .43 spikes MAE against 5.03 for the calibration mean. This uses recordings from the test cell and cannot demonstrate zero-shot transfer. See [all calibration budgets](conditional_summary.csv) and [protocol](BRIDGE.md).

## Reproduce

[Integrity audit](../integrity/) documents input and donor checks, remaining limits and the exact six-model continuation replay.

From a full checkout after installation with h5py available to the ML interpreter, run `bash phase9/external.sh` for the locked recordings and `bash phase9/replay.sh` for the simulation continuation. Run `python phase9/figure.py` with Matplotlib for the figure. External downloads use several GB. Both scripts respect the Dec 29 2026 deadline for new runs. The synthetic replay restores initial checkpoints and original profiles. It does not reconstruct pretraining. The original training run required converting a NumPy learning-rate scalar to a Python float to reload the cosine optimizer state. The runner now stores it as a float. [Claim ledger](CLAIMS.md)
