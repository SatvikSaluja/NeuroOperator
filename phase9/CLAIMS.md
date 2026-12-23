# Evidence index

| Claim | Saved evidence | Code |
|---|---|---|
| 128 synthetic profiles, constant versus cosine training, three seeds, voltage and F1 | [Seeds](long_scores.csv), [paired intervals](long_pairs.csv), [verification](long_verification.txt) | [Simulation](long_sim.py), [train and score](long.py), [independent check](check_long.py) |
| 70 recordings and selected stimuli | [Manifest](sources.json), [second study](temperature.json), [cells](cells.csv), [sweeps](sweeps.csv) | [Acquisition](fetch9.py), [additional subjects](temperature.py), [extraction](windows9.py) |
| Primary transfer, silent donors and rest baseline | [Donors](scores.csv), [summary](summary.csv), [paired tests](pairs.csv), [verification](external_verification.txt) | [Evaluation](evaluate.py), [summaries](summarize.py), [audit](audit.py) |
| Step RMSE change in seven groups | [Per seed](transfer.csv), [group scores](transfer_summary.csv), [paired differences](transfer_pairs.csv) | [Prediction](bridge.py), [aggregation](bridge_summary.py), [figure](figure.py) |
| Current thresholds, firing regimes | [Grid](thresholds.csv), [diagnostics](diagnostics.csv) | [Diagnostic](bridge.py) |
| Native crossing retention, human L5 misses | [Native scores](sampling.csv), [grid](grid_summary.csv), [donors](grid_cells.csv) | [Native check](sampling.py), [resolution sweep](grid9.py) |
| Within-cell calibration | [Voltage](conditional_summary.csv), [counts](count_summary.csv) | [Waveforms](bridge.py), [count fit](evaluate.py), [count scoring](summarize.py) |

Prior README claims and negative results remain indexed in [Phase 8](../phase8/CLAIMS.md).
