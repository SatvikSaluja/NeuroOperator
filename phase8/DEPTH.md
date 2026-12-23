# Fixed-budget L5 data versus optimization study • 23 Dec 2026

Lock before seeing replication scores. No human data. Compare the archived adapted GRU (64 profiles, 200 updates) to continuing that same fit to 2400 updates with 64 profiles, and fitting the identical pretrained initialization for 2400 updates on 512 profiles (original 64 plus 448). Also score the expanded fit at 200. Unchanged Adam, batch order generator, waveform MSE, clipping, seeds 11/29/67. No validation selection or early stopping. Fixed endpoints only.

New train indices 8200000–8201791 in train stream. Independent final 128 profiles, test indices 8300000–8300511. As in the memory replication, first gain vector per consecutive four drives. No replication profiles used. Same synthetic L5 template. Save all paired scores, per seed and drive, pooled F1 ±1 ms, per-trace mV RMSE and mean-removed relative L2. No zero-norm or nonfinite traces permitted. Resample profiles 10000 times (813), averaging seeds within profile. Bootstrap pooled F1 from matched counts averaged as seed-specific F1. Five contrasts for three endpoints, Bonferroni 95% family intervals. Compare late vs early within each size, large vs small at each endpoint, and large late vs archived. Primary improvement requires large late vs archived upper bounds below zero on both errors and lower bound above zero on F1. No checkpoint selection. Atomic resume per profile and 100 updates. Stop below 35% discharging or Dec 29 20 UTC.

## Results

All three endpoints passed the specified joint rule. Intervals below are Bonferroni-adjusted paired profile bootstrap intervals across 15 contrasts. They condition on the three seeds. The 128 profiles are synthetic gain draws from one morphology.

| Training profiles | Updates | RMSE (mV) | Centered relative L2 | F1 ±1 ms |
|---:|---:|---:|---:|---:|
| 64 | 200 | 13.33 | .699 | .464 |
| 512 | 200 | 14.78 | .731 | .174 |
| 64 | 2400 | 8.07 | .411 | .878 |
| 512 | 2400 | 7.35 | .385 | .909 |

At 200 updates, expanding the training set raised RMSE by 1.45 mV [1.11, 1.76]. At 2,400 updates it reduced RMSE by 0.72 mV [0.39, 1.03]. The early relative-error contrast included zero. At batch size 16, the early budget gives 12.5 draws per training trace in expectation for 64 profiles and only 1.56 for 512. This is one plausible explanation. The experiment cannot separate all effects of exposure and optimization. No formal interaction test was registered.

Relative to 64 profiles and 200 updates, the expanded late fit reduced RMSE by 5.98 mV [5.50, 6.53], reduced centered error by .314 [.277, .353] and increased F1 by .446 [.418, .475]. Individual final F1 values were .871, .916 and .940. Each score pools spike matches within seed before averaging seeds. See [all conditions](depth_scores.csv) and [comparisons](depth_pairs.csv).

## Reproduction

After installation run `bash phase8/reproduce_depth.sh` from the repository root. The archive contains original L5 train and test profiles, initial pretrained weights and frozen controls. The script regenerates the additional HNN simulations and reruns the optimization study in its own resumable directory. The deadline and battery guard apply. The original pretraining is outside this rerun. Use `python phase8/depth_plot.py` with Matplotlib to redraw the figure.

[l5_weights.pt](l5_weights.pt) maps seeds 11, 29 and 67 to final adapted model state dictionaries. Load with torch.load using weights_only=True. Use [cell.py](cell.py) with the adapt arm and [depth.py](depth.py) for exact preprocessing and prediction.
