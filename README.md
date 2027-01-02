# NeuroOperator · Neuronal reconstruction and scientific inference

At 3 mV noise, the sparse analysis covered the true gain pair in 99.35% of 10,000 simulated trials. Treating A10 reconstructions as independent readings reduced coverage to 91.78% despite 99.95% assigned probability. On the separate voltage reconstruction benchmark the point MLP beat A10 on 8,326 of 10,000 profiles.

**[Run the CPU demo and inspect the evidence](validation/README.md)** · [Website](https://satviksaluja.github.io/NeuroOperator/) · [Theorem scope](validation/NOVELTY.md) · [Blind review](validation/review/README.md)

## Earlier simulation and fitting studies


A GRU [accelerated short synthetic traces](phase13/breakeven.csv) in a [CPU benchmark](phase13/speed.py), but [NEURON refinement](phase13/inverse.py) was crucial for [accurate parameter fitting](phase13/inference.csv).

[Phase 19 · Why averaging loses spikes](phase19/README.md) · [Native-rate controls](phase19/rate.py) showed that [aligning repeated spikes restored crossings but increased voltage error](phase19/rate_summary.csv). The [frozen human test](phase19/human.py) also found [higher error when predicted spikes were inserted](phase19/replicate_paired.csv).

[Phase 18 · Biological validation](phase18/README.md) · On 97 independent mouse donors, the [gated surrogate](phase18/neural.py) reduced [64 ms voltage RMSE from 5.256 to 4.794 mV](phase18/neural_fresh_summary.csv) but [missed all 81 spiking sweeps at 2 kHz](phase18/neural_fresh_scores.csv). A [native-rate check](phase18/native.py) found [82 spiking sweeps, all missed](phase18/native_summary.csv). [Scoring](phase18/scoring.py) · [Verification](phase18/verify.py)

[Phase 16 · Does feedback help?](phase16/README.md) · [Paired estimates](phase16/feedback_vs_frozen.csv) · [Experiment](phase16/feedback.py)

[Experimental design across four systems](phase15/STUDY.md) · [Paired results](phase15/paired.csv) · [Analysis](phase15/report.py)

| Result | Scope | Evidence |
|---|---|---|
| **1.994 mV** mean trace RMSE | 1,536 synthetic traces, three seeds | [Scores](phase12/final.csv) · [Evaluation](phase12/final.py) |
| **23.9×** faster per individual trace | One CPU thread, eight 64 ms L5 inputs, fastest eligible NEURON setting | [Costs](phase13/breakeven.csv) · [Timing](phase13/speed.py) · [Matching](phase13/frontier.py) |
| **28%** lower gain error with hybrid fitting | Secondary comparison against NEURON-only search, 10 seconds per fit | [Estimates](phase13/inference.csv) · [Intervals](phase13/inference_pairs.csv) · [Search](phase13/inverse.py) |

[One-page overview](SUMMARY.md) · [Full results and limitations](phase13/METHODS.md) · [Protocol](phase13/PLAN.md)

![CPU time and voltage error by trace length and parallelism](phase13/frontier.png)

## What the evidence supports

| Question | Verdict | Evidence and computation |
|---|---|---|
| Did the GRU outperform matched TCN and Fourier controls? | **Supported** on familiar templates. It had the highest error on the held-out L5 basket template. | [Scores](phase13/controls.csv) · [Intervals](phase13/controls_pairs.csv) · [Models](phase13/controls.py) |
| Can the surrogate replace NEURON for fitting? | **Not supported.** The GRU alone lost at ten seconds. Previously, composed-model refinement also showed no clear inhibitory-gain advantage with both populations observed. | [New estimates](phase13/inference_pairs.csv) · [Search](phase13/inverse.py) · [Earlier estimates](phase8/recover.csv) · [Earlier inversion](phase8/infer.py) |
| Did learned event placement beat linear splitting? | **Not supported** at either training rate. | [Intervals](phase13/continuous_pairs.csv) · [Encoder](phase13/continuous.py) |
| Does simulation pretraining establish human spike prediction? | **Not supported** on the exploratory donor validation comparison. | [Scores](phase12/normalized.csv) · [Analysis](phase12/scratch.py) |

## Reliability under shift

The [frozen fallback](phase14/fitting/fallback.py) accepted every case. At a 5 mV tolerance, [61 of 64 standard traces](phase14/fitting/standard_metrics.csv) passed, compared with [zero of 64 held-out basket traces](phase14/fitting/basket_metrics.csv) and [one of 20 Allen recordings](phase14/fitting/real_metrics.csv). [Independent count check](phase14/fitting/audit.txt) · [Audit script](phase14/fitting/audit.py) · [Fitting study and limitations](phase14/fitting/README.md)

## Limitations

The [speed study](phase13/frontier.csv) uses [repeated synthetic inputs](phase13/speed.py) for throughput. The reference is the training solver. Long traces incurred much larger errors. [Break-even](phase13/breakeven.csv) uses [estimated data generation cost](phase13/frontier.py). The [fitting experiment](phase13/inverse.py) used [noiseless somatic responses](phase13/inference_cases.csv), and its results do not establish recovery of real circuits.

## Reproduce

Run `bash phase13/rerun.sh` from a configured research checkout. See [requirements, costs and comparison counts](phase13/README.md). For the lightweight historical verification use `bash phase12/rerun.sh` with [these requirements](phase12/README.md).

[Historical results](CANONICAL_RESULTS.md) · [Earlier methods](METHODS.md) · [Study guide](NeuroOperator-Guide.md)
