# NeuroOperator

A CPU study of forward prediction, uncertainty and inverse recovery in a reduced HNN cortical network. The main result is negative. Prediction was cheap, but neural operators missed the waveform accuracy target and distorted evidence about inhibition.

Start with the [paper](REPORT.md), [faculty presentation](Faculty.pdf), [teaching guide](GUIDE.md), [methods](METHODS.md), [literature matrix](REVIEW.md), [decision gates](PLAN.md) and [CV text](CV.md). The reference run includes all 1,444 simulation records and 36 neural checkpoints. initial/ keeps superseded results for audit only.

## Execution

Run from the project root, Linux x86-64, Python 3.12. In this workspace the two preinstalled interpreters in env.sh suffice. No downloads are needed here.

```bash
source env.sh
"$ML" test_study.py
bash verify.sh
```

For a new installation, supply a C/C++ toolchain and make, then install the direct dependencies. Use CPU PyTorch if preferred. The original torch build was 2.11.0+cu130 running entirely on CPU. The direct package list is not a complete platform lock.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export SIM="$PWD/.venv/bin/python" ML="$PWD/.venv/bin/python"
bash setup.sh
bash run.sh
```

The vendor archive contains tracked HNN package sources and license at 47f411e4f7110d382416055730a4e0aa6647ac56. setup.sh compiles mechanisms into the isolated .local directory and sets import precedence through env.sh. The original workspace run used the matching prebuilt mechanisms. A separate rebuild matched pilot 0 exactly. Keep .local out of source control. GPU, macOS, Windows and a fresh pip installation have not been tested.

run.sh resumes unchanged configurations, skipping existing simulation files after parameter checks and completed fit checkpoints by name. It recomputes the pilot, logs, metrics and plots. An interrupted fit restarts that seed. For a clean replicate, copy the top-level scripts, requirements and vendor directory to an empty directory and run there. Never mix modified configurations with old files. Cohort definitions and seeds are versioned directly in generate.py, control.py, repeats.py and offgrid.py. The main fit configuration is in train.py, models.py and fit.sh. Set thread limits before importing numerical libraries. Six simulator workers and up to four training processes were used. The original interactive schedule overlapped some stages. Timing logs will differ.

## Artifact map

|Path|Contents|
|---|---|
|data/*.json|Rows [split, index, a, b, proximal ms, distal ms, event seed, double flag]. Pilot settings in simulate.py|
|data/*.npz|y in nA m, rows L2 and L5, dt .25 ms. spikes lists HNN response times including drive events without cell IDs, unsuitable for population rate inference. rows is JSON of recurrent source, target, receptor, base weight after gain, base delay. seconds and process peak RSS in KiB. params excludes split and index|
|out/*.pt|Torch weights, layer RMS, training and validation history, seed, best zero-based epoch and profiling. restore(name,seed) in train.py loads a model|
|out/pred.npz|Key model_split, array member by case by layer by time. Classical baselines have one member. out/fixed.npz stores control ensemble means and truth|
|out/forward.csv, fixed.csv|Case means, bootstrap bounds, and individual-fit summaries in forward.csv. Grid predictions marked diagnostic. See METHODS.md|
|out/coverage*.csv|Radius, observed whole-trace coverage, selective risks and spread association. Files for validation winner and full FNO|
|out/inverse.csv|Posterior-mean MAE, per-gain errors, MAP replay and 90% highest mass set coverage. Blank off-grid coverage intentional. us excludes bank construction|
|out/posterior.npz|Single-mask low-noise posterior probabilities and MAP audit arrays [true a,b, estimated a,b, replay error, gain MAE]. Noise-major rows. Also case losses for paired comparisons|
|out/adam.npz, adam.log|Multi-start fitted gains, clean truth, observed data, solver and replay diagnostics|
|out/profile.csv, statistics.txt, benchmark.txt, verification.txt|Training, paired contrasts, timing under load and sequential replay checks. out/control.log contains fixed runs|
|figures/|PDF and PNG versions made by figures.py|

Example for one fresh prediction after sourcing env.sh

```bash
"$ML" - <<'PY'
from train import *
with torch.no_grad():
    x=features([[1.,1.,26.,52.,0,0]])
    models=[restore('fno',s) for s in seeds]
    layers=sum(m(x)*scale for m,scale,_ in models)/len(models)
    print(layers.sum(1)[0,:8])
PY
```

The fifth field is ignored by the surrogate. Inputs are nominal schedules. No model should be deployed for biomedical decisions. Results are synthetic and conditional on a small circuit.

## Audit history

During verification, inspection of HNN drives.py showed seed plus drive-cell offset determines the random stream. The first experiment used adjacent seeds within a split. Although train and test ranges did not intersect, within-split independence was compromised. The corrected run uses stride 4096 between cases and reserves separate ranges for drives and cohorts. Fixed-seed comparisons intentionally share streams. The original files remain under initial/. The original selector also compared validation MSE normalized with different training scales for the half-data ablation. The corrected selector uses aggregate relative error on validation for all models. These changes followed the initial evaluation. This is an exploratory study with no fully untouched replication cohort. The original run used 10000*j+i+1 in design and 120000+2000*j+i for additional repeats. Original UQ selected half. Its logs and metrics should not be pooled with the corrected ones.

## Distribution

The local Git bundle can be cloned with `git clone NeuroOperator.bundle study`. SHA256SUMS covers code, documents, vendor archive, corrected data and results, and the historical run. Verify from the clone with `sha256sum -c SHA256SUMS`. The interactive scheduling scratch script under initial/ is retained as provenance only. Use run.sh for reproduction. Optional document export with Pandoc uses bash publish.sh. The research document combines REPORT.md, METHODS.md and REVIEW.md. Its numerical narrative is static and describes this archived snapshot.
