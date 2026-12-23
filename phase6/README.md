# Phase VI | Composing learned cells

[Held-out sparse random networks and coupling stress test](wiring-v1/README.md)

[Extended training on 16-cell rings](long-v1/README.md) · [Next independent test](long-v2/plan.md)

[Can training on paired timing interventions improve transfer?](delta-v1/README.md)

[Event counts and timing](count-v1/README.md) · [16-cell scaling](scale-v1/plan.md) · [Calibration](scale-v1/reliability.md)

[Training learned cells for feedback — two independent ring cohorts](feedback-v3/README.md)

[Cross-resolution experiment](grid-v1/methods.md) · [Offline grid explorer](grid-v1/index.html)

[Follow-up experiments on spike prediction, cell profiles and eight-cell feedback](ROUND2.md)

[Study and results](REPORT.md) · [Interactive viewer](cells-v1/index.html) · [Protocol](protocol.md)

After the repository setup (bash install.sh on a clean Linux checkout), run `bash phase6/run.sh` from the repository root. The pipeline uses the existing NEURON and PyTorch environments, saves data and checkpoints in cells-v1 and resumes on the same command. For a new run copy config.json, change id and pass the new file as the first argument. Keep a separate ID when modifying scientific code. Runs are single-threaded with a two-hour default cap. Create phase6/STOP for a cooperative stop. The initial launch history is documented in [incident.md](cells-v1/incident.md).

Open cells-v1/index.html in a browser to compare all 48 test schedules. In the tables cell 0 denotes L2 pyramidal and 1 denotes L2 basket. The numerical comparison uses the local NEURON wrapper. Large raw data and optimizer checkpoints are generated locally. The manifest hashes the generated files, which include machine-dependent timings.

**Supported** — two layer 2 template types, unseen parameter draws, a layer 5 transfer probe, step, ramp, noisy and receptor inputs, 42 model fits, sampled feedback pairs and rings, simulator sensitivities, small grid posteriors and whole-trace coverage.

**Not yet supported** — donor-level variation, experimentally recorded human responses, arbitrary dendritic geometries, a universal integration-grid operator or large recurrent networks.

## When does a learned correction transfer across time steps?

Exploratory reanalysis, December 22. The first experiment used 64 archived schedules at four integration resolutions. No model was retrained. Each curve uses a new physical solve at half the target step count. All methods are scored against the corresponding HNN grid at the same 80 output times. This tests transfer across integration steps, not arbitrary query grids or biological validity.

![Cross-grid errors](transfer.png)

The neural correction learned at 40 reference steps/ms was either frozen or multiplied by (40/n)² before adding it to the Q2 trajectory. F20Scaled instead changes coefficients inside the numerical solver by 40/n. At n=320 the scaled neural correction beats the frozen one on all 64 schedules. Its advantage over Q2 is only 0.000043 relative error and the paired interval crosses zero. The scaled numerical correction has the smallest mean at each resolution. A hypothesis for fresh experiments is that the leading smooth error shrinks while changes in spike timing remain disproportionately important.

[Paired comparisons](paired.csv) show scaled neural error minus each control with 10,000 paired bootstrap draws and descriptive 95% intervals. [Per-schedule errors](casewise.csv) preserve the pairing. Repeated grids do not add independent schedules. Run `source phase3/env.sh && MPLBACKEND=Agg "$ML" phase6/transfer.py` from the project root with the local Phase V caches. The script checks all 16 means against the archived results.

## Original December plan (prospective, separate from the completed cell experiments)

1. Dec 23–24. Register a fresh test cohort before training. Use disjoint schedules for development and testing. Compare ordinary HNN, Q2, F20Scaled, frozen and scaled neural corrections. Check reference agreement and wall time on a small pilot.
2. Dec 25–27. Fit one shared residual operator conditioned on step size on 40 and 160 steps/ms. Test interpolation at 80 and extrapolation at 320. Compare with the same architecture without step conditioning and with fixed quadratic scaling. Match data and update counts over three seeds. Freeze all choices before evaluation.
3. Dec 28–29. Test on at least 64 fresh schedules if pilot cost permits. Pair recipient swaps and excitatory/inhibitory gain perturbations on a prespecified subset. Stratify failures by spike-count changes after scoring. Report paired uncertainty, tails, latency, sensitivities and full runtime including the paid solve.
4. Dec 30–31. Reproduce the principal comparison, check public artifacts, publish a short report and an interactive resolution comparison if authorized. Preserve v1.0. Report a negative result if the numerical baseline wins.

Primary comparison proposed for registration is the shared operator versus F20Scaled at 320 steps/ms on fresh schedules. Require a paired interval below zero before claiming lower error. Report speed separately. Do not claim generalization to new cells or networks. A separate two-cell conductance-driven composition experiment is the follow-up, contingent on time.

For a smaller installation test use `bash phase6/run.sh phase6/smoke.json`. Its four two-epoch fits are for pipeline checks only.
