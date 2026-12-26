# NeuroOperator · Where neural surrogates help

**The clearest use for this GRU was to give an expensive search a better starting point.** It also predicted short traces quickly. Accuracy degraded on long rollouts and unfamiliar cell types.

### Predicting voltage

On 1,536 synthetic traces from three familiar HNN-Core templates, the three-seed GRU mean was 1.994 mV RMSE, 0.091 centered relative error and spike F1 of 0.989 at ±1 ms and 0.985 at ±0.5 ms. Matched-size TCN and Fourier re-implementations scored 4.88 and 7.39 mV. All three failed on the held-out L5 basket template, where the GRU was worst. [Comparison](phase13/controls.csv) · [Protocol differences](phase13/METHODS.md)

### Paying for predictions

On a separate eight-trace L5 panel, the GRU scored 1.83 mV at 64 ms. One CPU thread took 1.735 ms per individual trace versus 41.409 ms for the fastest qualifying NEURON variant. At batch 64 the GRU took 0.170 ms per trace, reusing the eight inputs. Estimated break-even was about 29,155 traces for that batch. With eight logical CPUs the batch-64 speed ratio fell to 24.8×. At 512 ms GRU error reached 17.63 mV. [Accuracy](phase13/frontier.csv) · [Costs](phase13/breakeven.csv)

### Fitting two conductances

On 32 new L5 parameter profiles, GRU search beat NEURON at one second but lost the ten-second primary test. At ten seconds, mean absolute gain errors were 0.02686 for GRU, 0.01781 for random search, 0.00588 for NEURON and 0.00422 for GRU initialization followed by NEURON. The hybrid difference from NEURON was −0.00166 [−0.00311, −0.00029], a secondary comparison. All fitted voltages were replayed in NEURON. Only two noiseless current steps and somatic sodium and potassium gains were tested. [Search table](phase13/inference.csv) · [Intervals](phase13/inference_pairs.csv)

### Claims we withdrew or softened

The earlier 2.163 mV was validation only. Standard linear splitting remains competitive with a learned event encoder. Our [six-rate test](phase13/continuous_pairs.csv) kept the internal grid fixed. It does not demonstrate discretization invariance. The [human validation study](phase12/normalized.csv) showed no reliable spike recovery. Neither simulated waveform accuracy nor optimization spread establishes mechanistic identifiability.
