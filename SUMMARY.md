# NeuroOperator | What carries over from a simulated neuron?

**A longer training recipe improved prediction on fresh simulated cells with familiar physiology. The same project found little evidence that simulation pretraining solves spike prediction in recordings.**

## Fresh synthetic test

We froze a 60-unit GRU and its shorter-training control before generating 128 new parameter profiles. Three cell templates and four stimulus families yielded 1,536 traces per seed. We averaged over three fitted seeds and resampled profiles together across both recipes.

| Cosine updates | RMSE, mV | Centered relative L2 | Spike F1 ±1 ms | F1 ±0.5 ms |
|---:|---:|---:|---:|---:|
| 7,200 | 3.289 | .1504 | .9746 | .9679 |
| 30,000 | **1.994** | **.0909** | **.9893** | **.9847** |

RMSE fell by 1.295 mV (paired 95% interval 1.239–1.355). Duration and learning-rate schedule length changed together. Intervals condition on the fitted seeds.

## Where the result stops

**Human recordings.** Across 22 validation donors, the normalized pretrained and scratch GRUs scored 7.658 and 7.742 mV. The difference was −0.083 mV (−0.185 to +0.019). Centered relative error favored pretraining (.692 versus .735). Both had zero spike F1 at both tolerances. Each donor counted equally. This exploratory comparison uses recorded baseline voltage.

**Timing.** In the earlier L5 cohort, splitting an event between adjacent bins reduced RMSE from 5.374 to 3.929 mV. Cubic placement reached 3.991 mV. The linear-minus-cubic interval included zero. Direct adaptation to fractional inputs did not shrink the advantage over rounding.

**Circuits.** After matched short adaptation, the first failed coupling shifted from 2.5× to 2× with longer training windows. In the last 32 ms of the 512 ms rollout, longer adaptation reduced RMSE from 24.20 to 12.09 mV. The window analysis has only eight schedules.

## Claims we withdrew or softened

* The previous 2.163 mV result was a validation estimate. The fresh test above supersedes it as the headline.
* Linear event splitting is standard interpolation. We measured its effects and make no novelty claim.
* Changing the output grid alone did not demonstrate input-resolution invariance.
* A synthetic waveform fit does not establish human spike prediction, identification of circuit mechanisms or a universal coupling boundary.

[Canonical table](CANONICAL_RESULTS.md) · [Comparison details](phase12/NOTES.md) · [Reproduction](phase12/README.md)
