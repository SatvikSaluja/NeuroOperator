# Where the error starts

[Locked protocol](plan.md) · [All interventions](summary.csv) · [Coupling and timing study](../stress-v1/README.md)

On 24 new matched schedules, replacing only excitatory L2 pyramidal templates with L5 increased excitatory error by **27.65 mV** (95% paired schedule bootstrap 26.93–28.32). Each schedule averages three fixed seeds and three topologies. We kept L2 basket cells, inputs, gain multipliers and edges identical. The model still uses its L2 encoder. This tests template mismatch, not transfer after adaptation.

| L5 substitution | Excitatory RMSE (mV) | Basket RMSE (mV) |
|---|---:|---:|
| Isolated | 34.65 | 3.86 |
| Ring | 33.75 | 17.34 |
| Rewired | 33.53 | 17.61 |
| Sparse | 34.38 | 12.65 |
| Sparse without E → I | 34.45 | 5.14 |
| Sparse without I → E | 34.95 | 12.40 |
| Sparse with true sender spikes | 34.32 | 3.99 |

Pyramidal failure persists in isolation. Basket errors depend on inputs from those cells. Cutting edges changes both the simulator and the prediction. Supplying reference incoming events keeps the target fixed and is diagnostic only. Neither intervention distinguishes individual ion channels from morphology.

## What the frozen models use

Against unchanged L2 sparse targets, mean cell RMSE was 5.75 mV intact, 12.76 with the model matrix zeroed, 9.92 with all four gains set to one including event scaling, 28.07 without external synaptic events, and 27.11 without any synaptic events. Injected current remains. With both simulator and model disconnected, RMSE was 4.81 mV. Masking can create unfamiliar inputs.

Separate [morphology models](probes.csv) take either physical descriptors or responses to diagnostic pulses. Replacing standardized features with their training means raised error from 11.21 to 18.72 mV for descriptors and 11.36 to 18.91 for pulses. The circuit models never received pulses.

## Horizon and parameter limits

For continuous 256 ms runs, each successive 64 ms window used a fresh stimulus block. Only the clock feature repeated. The simulator, hidden states and synaptic histories continued. At 1×, errors were 5.75, 17.72, 16.88 and 17.29 mV. Spike F1 fell from .962 to .687 in window two. At 4× the errors were 11.28, 22.89, 22.96 and 21.95 mV. All outputs stayed finite. Window F1 counts actual crossings within each window, with no matching across its edges. These tests cannot distinguish clock effects from hidden-state drift or changed initial conditions.

![Joint gain displacement](extrapolate.png)

For each cell, retain the signs of the four gain deviations and set all magnitudes to the same radius. At 15%, 20% and 30%, RMSE was 5.85, 9.07 and 11.56 mV. F1 first missed .90 at 20%. This joint corner sweep does not isolate a specific parameter.

## Verification

Run bash phase6/check.sh after the long-v2, morphology and stress-v1 runs. It resumes saved cases and predictions. The standalone audit verified the primary mean and equality of short and long prefixes for the unit sparse reference and three predictions (1e-6 mV tolerance for predictions). The [ring recount](../recount.py) used saved forecasts only, yielding 5.867, 5.979 and 5.961 mV for seeds 11, 29 and 67 after 9,216 updates on 256 schedules. See [earlier cohort reconciliation](../wiring-v1/README.md). The experimental cutoff is December 29, 2026 at 20:00 UTC.
