# Frozen connectivity transfer test
Use all three isolated/pair-trained 9,216-update models. Retain the 2,304 checkpoint as a historical comparator. No fitting, tuning, or test-based stopping. Generate 128 independently randomized schedules of 16 cells, balanced by stimulus family. Reuse each exact input, gain vector and cell ordering across these directed networks with no self-edges and four-bin delays.

* Ring replicates the previous control.
* Rewired selects one uniform opposite-type source per target, preserving input type and weight exactly but allowing branching and zero outdegree.
* Sparse selects two distinct E and two distinct I sources per target uniformly, including within-type edges. Each edge has one quarter nominal conductance to keep total incoming weight comparable on average across the network. This does not match individual input balance.
* Full uses the same sparse graph with nominal per-edge weights. Compare to normalized sparse for load sensitivity.

Primary contrast on sparse, 9,216 updates, is online voltage RMSE minus the same models driven by an independent incorrect graph drawn from the same ensemble with exactly matched input counts by type. Require upper 95% paired bootstrap endpoint below zero to claim predictive benefit of correct wiring. Do not equate benefit with equivalence to the ring or accurate replacement. Report disconnected baselines, changes from ring, timing F1 at 1 ms, forced-input diagnostics, and relative error on the change from ring. Average seeds after scoring. Bootstrap 10,000 draws over entire graph/schedule pairs. Graph and stimulus are jointly sampled, not crossed. No deletion of disconnected or difficult draws. Report failures. Confirm reference replay and online spike consistency.
