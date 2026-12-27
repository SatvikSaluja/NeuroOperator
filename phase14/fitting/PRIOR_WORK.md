# Scope of comparison

- [Sobolev training](https://arxiv.org/abs/1706.04859) supervises derivatives as well as values. The optional gate tests whether this helps near neuronal spikes.
- [Derivative-informed neural operators](https://arxiv.org/abs/2206.10745) learn parametric maps and Jacobians. The candidate here uses soma voltage and matched spike times.
- [Meta-learning for biophysical neuron fitting](https://pmc.ncbi.nlm.nih.gov/articles/PMC13252523/) already targets fitting voltage recordings with learned models. This study times a frozen forward surrogate followed by numerical optimization.
- [Gaussian-process Bayesian optimization](https://arxiv.org/abs/1206.2944) models a scalar cost. Here the cost is voltage MSE, compared to a pretrained trajectory model.
- [BluePyOpt](https://bluepyopt.readthedocs.io/en/latest/) and [Allen perisomatic models](https://brain-map.org/our-research/computational-modeling/perisomatic-biophysical-single-neuron-models) fit electrophysiological responses using multiple features. The evolutionary arm here minimizes one waveform objective.
- [sbi](https://github.com/sbi-dev/sbi) and [Tolley et al.](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011108) tackle simulator inversion and ambiguity. Our comparison uses elementary rejection ABC followed by numerical refinement, not neural posterior estimation.
- [Jaxley](https://github.com/jaxleyverse/jaxley) differentiates through compartmental simulations. This checkout has no validated equivalent for the full HNN mechanism set, calcium state and morphology. No differentiable-simulator contrast. This is a local implementation limitation.
- [Conformal risk control](https://arxiv.org/abs/2208.02814) calibrates monotone losses under exchangeability. Biological transfer may violate those assumptions.

These precedents preclude attributing derivative supervision, amortized fitting, numerical refinement or calibration to this study. This focused review cannot establish priority.
