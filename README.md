# NeuroOperator

Can a model predict cortical activity accurately and still get the underlying biology wrong?

![Speed versus waveform error. The adaptive numerical solver was faster and more accurate than the best neural hybrid.](docs/pareto.png)

We tested neural operators, numerical solvers and hybrids on a 24-cell [HNN-Core](https://github.com/jonescompneurolab/hnn-core) circuit. The teal line connects the best speed–accuracy trade-offs.

The best neural hybrid achieved **0.45% mean relative dipole error** across 256 held-out simulations and **9.3× speedup** over stock HNN-Core on 24 CPU timing cases. A specialized numerical solver achieved **0.024% error at 9.8×**.

## Limitations

These results measure agreement with a fixed simulation grid in one small circuit. We haven't tested larger networks or human recordings. Even with near-perfect waveform predictions, inhibitory strength remained difficult to infer from sparse observations.

## Negative results

In a separate voltage study, [timing-sensitivity training](phase6/delta-v1/) increased ring error by 0.20 mV. [Mixed-strength training](phase6/stress-v1/) failed to extend the reliable coupling range. [L2 models failed on L5 cells and longer rollouts](phase6/check-v1/). On one unfitted human specimen, no predicted spikes matched within ±1 ms.

## Quickstart

Run the Phase I reproducibility check from the repository root on Linux x86-64 with Python 3.12, venv, make and a C/C++ compiler.

```bash
bash install.sh
bash verify.sh
# Expected final line: Seed 11 FNO history and weights matched exactly
```

[Interactive results](https://satviksaluja.github.io/NeuroOperator/) · [Illustrated study](NeuroOperator-Guide.md) · [Methods](METHODS.md) · [Results](phase5/results/forward.csv) · [Timings](phase5/results/timing.csv)
