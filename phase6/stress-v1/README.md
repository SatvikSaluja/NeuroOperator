# When recurrent composition fails

[Plan](plan.md) · [All arms](summary.csv) · [Paired contrasts](paired.csv) · [Independent confirmation](../stress-v2/summary.csv) · [Layer controls](../check-v1/README.md)

Frozen E and I GRUs generate their own spikes online in new 16-cell sparse graphs. Each target receives two excitatory and two inhibitory edges. Unit coupling divides each nominal edge weight by four to match total graph conductance to the one-input ring. This rule predates the wiring results ([1fed3fa](https://github.com/SatvikSaluja/NeuroOperator/commit/1fed3fa)). It does not preserve realized synaptic current. Errors are means of per-cell voltage RMSE across schedules and three seeds. F1 uses one-to-one upward 0 mV crossings within ±1 ms, pooled within each seed.

![Coupling sweep with pointwise paired schedule bootstrap intervals](../check-v1/boundary.png)

On 64 schedules, 1× to 4× raised RMSE from 5.64 to 11.31 mV (paired difference 5.67, 95% CI 4.65–6.70). Feeding true presynaptic spike times reduced 4× error to 5.16 mV, a gap of 6.15 [5.30, 7.03]. This diagnostic removes feedback errors and changes subsequent inputs. It cannot isolate a causal fraction or guarantee an upper bound.

The first failure on the original grid was 4×. Adding 2.5, 3 and 3.5× on those same schedules placed the first F1 miss at 3.5×. Lines interpolate monotone sample means. Bands resample whole schedules 10,000 times, holding seeds fixed. On 64 fresh confirmation schedules even 3× missed .90 F1 (.894). There is no universal critical gain.

## Can training fix it?

At 4×, equal 64-update adaptations on unit-only, mixed, jittered mixed and self-feedback examples scored 11.39, 11.15, 11.42 and 11.85 mV. The small mixed advantage failed to replicate with 256 new training graphs and 768 updates. Mixed minus unit-only was −0.033 mV [−0.420, +0.364] at 4× ([paired confirmation](../stress-v2/paired.csv)). Both helped versus frozen at 3.5× but neither cleared either threshold there. The from-scratch direct GRU scored 10.79 mV on the timed unit subset. Unequal pretraining prevents attributing the gap solely to composition.

At unit coupling, 16/32/64/128 cells scored 5.20/5.81/5.54/5.87 mV on 12 schedules each. At fixed total weight, degree 2/4/8 scored 5.70/5.34/4.80 on 24 schedules. These small samples do not establish scale independence.

## Practical choice

![Warm and amortized solver comparison](cost.png)

[Timings](cost.csv) use 12 warm CPU cases per gain, seed 11, against 80 steps/ms by construction. The composed model beat 10 steps/ms on warm time and error at both gains. At 10,000 uses, setup adds 71.25 ms per call. On an equal 1×/4× mix the 20-step solver beats it on both metrics. [Routing](../check-v1/routing.csv) reconstructs means from measured arms. Sending ≥3× directly to 40 steps/ms gives 6.19 mV at 53.0 ms warm or 60.1 ms at 100k uses, between 20 and 40 steps/ms. Running the model first costs another 8.9 ms without changing decisions. No routing overhead measured.

The [risk screen](sensitive.csv) at a calibration-selected threshold caught 32/45 errors above 10 mV with 21 false alarms on 320 correlated cases. It uses completed predictions before reference access. AUROC .927 versus .903 for gain alone was inconclusive. On [one unfitted Allen specimen](allen.csv), none of 15 recorded spikes matched within 1 ms for either template or learned models. This is exploratory.

Run bash phase6/stress.sh then bash phase6/confirm.sh from the root with prior long-v2 checkpoints and timing records available. Local simulation arrays and weights are excluded from git.
