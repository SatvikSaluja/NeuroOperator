# Research positioning and references

This focused review extends the Phase I matrix and Phase II architecture audit. It distinguishes methods that address pieces of this question from evidence about this particular circuit. It is not a systematic priority search.

## What the graph represents

[Gilmer et al.](https://arxiv.org/pdf/1704.01212) separate message, update and readout operations. Their distinction makes it possible to replace intercell messages with local features while holding the decoder fixed. [Li et al., graph kernel networks](https://arxiv.org/pdf/2003.03485) learn an integral operator by neighborhood aggregation. Our weights instead come from synaptic contacts and our learned component is the source and recipient transform. Receptor normalization sacrifices absolute between-receptor scales. It is an inductive bias, without a physical conservation guarantee.

[MeshGraphNets](https://arxiv.org/abs/2010.03409) evolve physical states over graphs. [GINO](https://arxiv.org/abs/2309.00583) combines geometric integral transforms and latent Fourier processing for irregular domains. Neither geometric adjacency nor a regular latent grid is required to identify the synapses of this fixed circuit. We therefore tested delayed directed transport and a source-shuffle control. Unlike a recurrent rollout, one message step cannot explicitly model feedback cascades. Geometry transfer and discretization convergence remain untested.

## Neural simulation and inverse evidence

[Compartmental neuron surrogates](https://pmc.ncbi.nlm.nih.gov/articles/PMC11318869/) already exploit spatially resolved synaptic inputs and state history. [Ultrafast microcircuit simulation](https://pubmed.ncbi.nlm.nih.gov/36341568/) provides related precedent for using neural surrogates within circuits. The latter comparison is at abstract level. Recipient-aware learning is therefore an existing idea. Rolling a learned neuron forward with access to state is a different information contract from directly forecasting a complete dipole using only external events.

[Ghafourpour, Anastassiou, Anandkumar and collaborators](https://arxiv.org/abs/2611.06933) model human somatic voltage and spike timing with conditioned operators. Their stimulus and cell descriptors motivate separating exogenous information from identity. Signed population currents lack the somatic voltage threshold behind their gated loss. Our matched interventions measure timing and direction without imposing such a gate. See the [Phase II implementation audit](../phase2/REVIEW.md) for architecture and source limitations.

[HNN](https://hnn.brown.edu/) links circuit activity to current dipoles. The [connectivity DataFrame proposal](https://github.com/jonescompneurolab/hnn-core/pull/1322) informs our section-resolved export, implemented against the archived grouped API. [Tolley, Jones and collaborators](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011108) study inference with biophysical neural simulators and the role of observations and parameterization. We use a tractable grid and detailed posterior-mean replays. This isolates forward-model error but does not benchmark neural posterior estimation. The NeuroTwinBench connection is the test of biological recovery against known truth even when recorded activity is well reproduced.

## Learning changes and discrepancies

[Derivative-informed neural operators](https://arxiv.org/abs/2206.10745) explicitly target parameter sensitivities. Here a training pair shares stochastic inputs and supervises finite changes. A matched waveform arm controls for extra data. Step dependence limits any interpretation as exact Jacobian matching. [Residual multi-fidelity operator learning](https://link.springer.com/article/10.1186/s40323-023-00249-9) motivates a coarse prediction plus learned discrepancy. Comparing direct, linear and residual maps from identical coarse trajectories distinguishes solver information from correction quality.

The defensible distinction is the joint experiment on matched pooled events, a circuit-specific absent path, gain perturbations and independent replays under both information budgets. The reviewed sources do not establish whether this precise protocol has been used elsewhere. We claim no first use of graph operators, recipient conditioning, derivative supervision or HNN inference.
