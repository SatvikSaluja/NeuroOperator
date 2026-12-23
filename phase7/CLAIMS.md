# README evidence

| Claim | Saved evidence | Computation |
|---|---|---|
| Human spiny L2/3 selection, 8 + 8 disjoint donors, 229 test sweeps, 56 ms onset | [Manifest](sources.json), [counts](cells.csv) | [Selection](fetch.py), [windows](extract.py), [checks](verify.py) |
| Frozen voltage and spike scores | [No-fit estimates](nofit-ci.csv), [sweeps](nofit-curves.csv) | [Evaluation](real.py), [metrics](common.py) |
| Four fitted baselines, no pretraining advantage and no predicted spikes from either fitted GRU against 38 recorded | [Cell/seed counts](fitted.csv), [paired intervals](fitted-ci.csv) | [Fits](real.py), [independent recount](verify.py) |
| L5 improvement | [frozen-L5 and tune-L5](layer.csv) | [Simulation](simulate.py), [comparison](layer.py) |
| Coupling and horizon failures | [1.0frozen and 4.0frozen](feedback.csv), [weak-continuous](drift.csv) | [Circuit controls](circuits.py) |
| Missed human alarms | [Allen-tune](subgroups.csv), [calibration](calibration.csv) | [Scoring](screen.py), [application](subgroups.py) |
| Historical 24-cell speed and accuracy comparison | [p34 and tight8net](../phase5/results/timing.csv), [forward scores](../phase5/results/forward.csv) | [Timing](../phase5/bench5.py), [plot](../phase5/pareto.py), [scoring](../phase5/forward5.py) |
| Replay success condition | [Archived table directory](./) | [Comparison loop](run.sh) |
