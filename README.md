# NeuroOperator

A recurrent model predicted short simulated neuron traces accurately, but matched no spikes in the [human validation comparison](phase12/normalized.csv) using [the same normalization for pretrained and scratch models](phase12/scratch.py).

| Fresh synthetic test | Three-seed mean |
|---|---:|
| Voltage RMSE | **1.994 mV** |
| Mean-removed relative L2 | **0.0909** |
| Spike F1 within ±1 ms | **0.9893** |

[Scores including ±0.5 ms](phase12/final.csv) · [Locked evaluation](phase12/final.py) · [Independent scoring](phase12/check_final.py) · [One-page summary](SUMMARY.md)

## What the evidence supports

| Question | Verdict | Evidence and computation |
|---|---|---|
| Did longer training improve prediction? | **Supported.** The longer cosine recipe reduced error on matched fresh inputs. | [Paired intervals](phase12/final_pairs.csv) · [Script](phase12/final.py) |
| Does preserving event timing help? | **Supported against bin-left rounding.** Linear splitting is standard off-grid interpolation. Our contribution is measuring the effect on these models. | [Timing scores](phase12/events.csv) · [Script](phase12/events.py) |
| Is linear splitting clearly better than cubic placement? | **Unsupported.** The RMSE interval includes zero. | [Intervals](phase12/events_pairs.csv) · [Script](phase12/events.py) |
| Did longer adaptation resolve strong coupling? | **Unsupported.** The longer arm failed sooner in the coupling sweep but had lower error in the last rollout window. | [Sweep](phase12/short.csv) · [Windows](phase12/long.csv) · [Script](phase12/coupled.py) |
| Did simulation pretraining reliably improve human prediction? | **Unsupported.** Centered error improved, but the RMSE interval includes zero. | [Matched comparison](phase12/normalized_pairs.csv) · [Script](phase12/scratch.py) |

## Limitations

The [synthetic test](phase12/fresh_manifest.csv) varies gains and inputs on fixed [HNN-Core templates](phase12/generate_final.py). It does not establish transfer to new biological cells. The [human comparison](phase12/human.csv) is exploratory and uses [recorded baseline voltage](phase12/baselines.py). The [circuit study](phase12/short_pairs.csv) used [short fine-tuning](phase12/coupled.py) on previously studied schedules. Its failure threshold is specific to that setup.

## Reproduce

With Python, NumPy and SciPy installed, run `bash phase12/rerun.sh` to verify the synthetic predictions and regenerate the canonical tables. Add `--retrain` with PyTorch installed to refit the shorter baseline. [Replay scope and requirements](phase12/README.md) · [Runner](phase12/rerun.sh)

[Canonical results](CANONICAL_RESULTS.md) · [CSV](CANONICAL_RESULTS.csv) · [Claims we withdrew or softened](SUMMARY.md#claims-we-withdrew-or-softened) · [Methods](METHODS.md) · [Study guide](NeuroOperator-Guide.md)
