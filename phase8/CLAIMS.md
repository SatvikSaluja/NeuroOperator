# Evidence for README and Phase 8 conclusions

| Finding | Output | Script |
|---|---|---|
| Sodium gain is decodable even without training. Hidden intervention failed against zero change in every seed. | [Na_gain](probes.csv), [edits](edits.csv), [clamping](edit_control.csv) | [Input features](../phase6/fit.py), [probe](probes.py), [controls](edit_control.py) |
| L5 coverage and intervention results | [Coverage](coverage.csv), [paired outcomes](interventions.csv), [patterns](patterns.csv), [regression](regression.csv), [direct pairs](cell_pairs.csv) | [Simulation](generate.py), [fit](cell.py), [evaluation](cell_eval.py) |
| Near-threshold firing and loss comparisons | [Onset intervals](onset.csv), [latency](latency_pair.csv) | [Scoring](cell_eval.py), [latency fit](latency.py) |
| Coupling gain is window dependent | [Boundary](boundary.csv), [gains](gain.csv), [sensitivity](bins.csv) | [Perturbation](feedback.py), [bin test](bins.py) |
| Scaling, break-even, graph composition and hybrid | [Cost](cost.csv), [paired errors](cost_pairs.csv), [timing repeat](reclock.csv) | [References](bench_sim.py), [cost and plot](scale.py), [repeat](reclock.py), [solver](refchecks.py) |
| Drift and resynchronization | [Windows](drift.csv), [cost](sync.csv) | [Continuous solver](sync_sim.py), [history replay](drift.py) |
| No clear inverse advantage. Grid width collapse. | [Estimates](inverse.csv), [comparisons](recover.csv), [Jacobians](sensitivity.csv) | [Inversion](infer.py), [replay](replay.py), [widths](sensitivity.py) |
| Human split, step count, scoring window and correction | [Cells](../phase7/cells.csv), [provenance](provenance.csv), [precommitment](../docs/plans/phase7/PLAN.md) | [Extraction](../phase7/extract.py), [audit](audit.py) |
| Both fitted GRUs missed all 38 spikes. F1 tolerance, raw and centered error. | [Donor results](../phase7/fitted.csv), [intervals](../phase7/fitted-ci.csv), [native counts](native.csv), [strata](outside.csv) | [Training](../phase7/real.py), [metrics](../phase7/common.py), [native](native.py), [strata](outside.py) |
| Reproduction scope | [Phase 7 hashes](clone.csv), [audit totals](audit.csv), [session verification](verification.txt) | [Clone](replay7.sh), [audit](audit.py), [runner](run.sh), [comparison](compare.py) |
| Recurrent memory at fixed gradient horizon | [Seeds](context.csv), [paired contrasts](context_pairs.csv) | [Reset controls](cell.py), [evaluation](matched.py) |
| First passage plus count | [Seeds](joint.csv), [paired contrasts](joint_pairs.csv) | [Loss](cell.py), [evaluation](matched.py) |
| Time-aligned sodium intervention and paired probe intervals | [Edit](switch.csv), [paired contrasts](switch_pairs.csv), [R²](probe_pairs.csv) | [Simulator](switch.py), [edit and probes](switch_eval.py) |
| Training diversity and budget at fixed architecture, per-seed results | [Scores](depth_scores.csv), [15 paired contrasts](depth_pairs.csv) | [Simulation](depth_sim.py), [training](depth.py), [independent scoring](check_depth.py), [figure](depth_plot.py) |
| Memory replication, policy shift and zero spike F1 | [Scores](replica_scores.csv), [6 paired contrasts](replica_pairs.csv) | [Replication](replicate.py) |
