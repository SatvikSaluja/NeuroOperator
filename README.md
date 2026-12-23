# NeuroOperator

**A model can lower voltage error while missing every spike.** We tested whether neural surrogates trained on simulated cortical cells transfer to human recordings, and where they fail in recurrent circuits.

## Human recordings

Eight Allen donors for fitting, eight different donors for testing. On 229 held-out current steps, fine-tuning reduced voltage RMSE from 15.49 to 4.60 mV. The scratch GRU reached 4.50 mV. **Both fitted GRUs predicted zero of 38 observed spikes.**

| Model | RMSE (mV) | Mean-removed relative error | Spike F1 (±1 ms) |
|---|---:|---:|---:|
| Frozen GRU | 15.49 | 2.911 | 0 |
| Fine-tuned GRU | 4.60 | .841 | 0 |
| Scratch GRU | 4.50 | .717 | 0 |
| Spike-history GLM | 5.85 | 1.197 | .020 |
| Leaky integrate-and-fire | 13.42 | 2.270 | .024 |

These are exploratory results on spiny human L2/3 cells. Each window includes only 56 ms after onset. F1 excludes cells where both traces were silent. [Methods and intervals](phase7/) · [Claim sources](phase7/CLAIMS.md)

## Where simulation transfers

| Claim | Evidence |
|---|---|
| L5 training helps on new synthetic L5 gain profiles | Supported. RMSE fell from 32.27 to 12.95 mV. |
| The composed model stays accurate at stronger coupling or over longer runs | Not supported. Quadrupling coupling doubled RMSE. The first window beyond training also failed. |
| Simulation pretraining beats scratch training on these human steps | Not supported. |
| Ensemble disagreement reliably warns of human voltage failures | Not supported. It missed all 17 fine-tuned failures above 10 mV. |

[Ten failure modes and attempted fixes](FAULTS.md) · [Run Phase 7](phase7/run.sh)

## Earlier dipole benchmark

![CPU speed versus dipole error](docs/pareto.png)

On a separate 24-cell HNN-Core simulation benchmark, the numerical solver was faster and more accurate than the neural hybrid. [Results](https://satviksaluja.github.io/NeuroOperator/) · [Study guide](NeuroOperator-Guide.md) · [Methods](METHODS.md)

## Quickstart

```bash
bash install.sh
bash phase7/run.sh
# Expected on the original environment: Phase 7 tables reproduced exactly.
```
