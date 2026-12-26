# Timing protocol

Exploratory replay of Phase12 profiles 870001–870008, all four drives and three templates. Fixed GRU60 30k seeds 11/29/67. One CPU thread, resident model or cells, raw arrays to voltage including features and initialization, excluding loading and construction. Batch 1,8,32 for both, independent simultaneous NEURON cells, one warm call then three full passes, median wall time per trace per template then equal average across templates and seeds. Compare speed ratio of means, >1 faster. Require NEURON replay within 1e-5 mV of archived reference. Report mean trace RMSE, centered relative, pooled F1 ±1/.5 ms. No selection. CUDA only if available.

# Prior-work controls

Adaptations only. Beniaguev et al. inspired seven causal convolutions width 32 kernel 3 dilations 1 through 64 doubling. NOBLE-inspired offline Fourier control width 16, three spectral layers 16 modes plus pointwise maps. Same training tensors as GRU60, batch 16, 30k Adam cosine .002 to .0001, clip 1, normalized MSE, seeds 11/29/67. No tuning or early stopping. Four paired comparisons against saved 30k GRU predictions, overall and L5 only, all 128 Phase12 profiles. Exploratory reuse. Same four metrics. Lower RMSE supported if upper paired 95% bootstrap limit below zero. Record parameter counts. No claim of exact replication or real-time operation.
