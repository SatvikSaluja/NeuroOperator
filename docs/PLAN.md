# Prospective gates

1. Compare methods and specify contrasts before fitting. No priority claim.
2. Pilot Jones 2009 small mesh with scaled proximal AMPA and L5 basket to pyramidal GABA-A. Require finite additive outputs, measurable change and repeatability. Use local perturbations around the example, not physiological priors.
3. Fit ridge, PCA regression, MLP, CNN, DeepONet and Fourier models. Select by validation only. H1 target mean aggregate relative L2 below .25 and improvement over mean trace.
4. H2 compare shifts and twice sampled outputs vs interpolated fixed models. H3 examine absolute peak timing misses over 2 ms among errors below .25. Report paired resampling uncertainty.
5. H4 compare sparse noisy recovery to chance and simulator likelihood on a small finite library. Require simulator replay and improvement over prior mean for surrogate design use.
6. H5 check nominal vs observed whole-curve coverage and risk retaining low spread predictions. Require at least .8 ID coverage at .9 nominal for design.
7. H6 evaluate paired masks directly on HNN. Only recommend surrogate design if preceding accuracy, recovery and calibration gates pass and simulator confirms ordering.
8. Archive predictions, seeds, configuration, timing and checks. Treat small samples as exploratory.
