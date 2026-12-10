# NeuroOperator

Can a model predict cortical activity accurately and still get the underlying biology wrong?

NeuroOperator explores that question in a 24-cell cortical circuit simulated with [HNN-Core](https://github.com/jonescompneurolab/hnn-core). It compares neural operators, numerical solvers and hybrids that learn to correct a cheaper simulation.

On 256 held-out simulations, the best neural hybrid achieved **0.45% mean relative error** in the current dipole waveform. It ran **9.3× faster** than stock HNN-Core in a 24-case CPU benchmark. A specialized numerical solver was faster and more accurate still.

Even with near-perfect waveform predictions, inhibitory strength remained hard to recover from sparse measurements.

[Read the illustrated study](NeuroOperator-Guide.md) · [Explore the results](phase5/results/forward.csv)
