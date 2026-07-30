import csv

import matplotlib.pyplot as plt
import numpy as np
from assess import out
from design import base, traces
from followup import correction
from matplotlib.backends.backend_pdf import PdfPages

from evaluate import norm

navy = "#182d4a"
teal = "#00766b"
rust = "#bc4c28"
grey = "#64758c"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.edgecolor": grey,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "xtick.color": grey,
        "ytick.color": grey,
    }
)


def pair():
    return plt.subplots(1, 2, figsize=(11.4, 3.7), layout="constrained")


def save(fig, key):
    for ext in ["pdf", "png"]:
        fig.savefig(base / f"figures/{key}.{ext}", dpi=200)
    plt.close(fig)


def read(k):
    with (out / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    raw = np.load(out / "forward.npz")
    y, z = raw["y"].sum(1), raw["z"].sum(1)
    i = np.argsort(norm(z - y) / norm(y))[31]
    fig, (a, b) = pair()
    for curve, c, label in [(y[i], navy, "Original"), (z[i], rust, "Reassigned")]:
        a.plot(curve * 1000, color=c, lw=1.7, label=label)
    a.set(
        title=f"A   Same population events, case {i}",
        ylabel="Aggregate dipole (pA m)",
        xlabel="Time (ms)",
    )
    f = correction()
    diff = (f(traces("lowswap")) - f(traces("lownew"))).sum(1)
    for curve, c, label in [
        (z[i] - y[i], navy, "HNN"),
        ((raw["graph"][1, i] - raw["graph"][0, i]).sum(0), rust, "Graph"),
        (diff[i], teal, "Corrected"),
    ]:
        b.plot(curve * 1000, color=c, label=label)
    b.set(
        title="B   Change after reassignment",
        ylabel="Dipole difference (pA m)",
        xlabel="Time (ms)",
    )
    for ax in (a, b):
        ax.margins(y=0.24)
        ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    save(fig, "recipients")
    fig, (a, b) = pair()
    rows = [r for r in read("forward") if r["split"] == "new"] + read("multifidelity")
    for idx, (k, label) in enumerate(
        [
            ("graph", "Graph"),
            ("node", "Recipient"),
            ("H", "Phase II H"),
            ("coarse", "Coarse HNN"),
            ("direct", "Direct"),
            ("constrained", "Constrained"),
        ]
    ):
        r = next(r for r in rows if r.get("model", r.get("name")) == k)
        v, l, h = [float(r[f]) for f in ["rel", "lo", "hi"]]
        a.errorbar(
            v,
            idx,
            xerr=[[v - l], [h - v]],
            fmt="o",
            capsize=3,
            color=teal if idx >= 3 else navy,
        )
    a.set(
        yticks=range(6),
        yticklabels=[
            "Graph",
            "Recipient",
            "Phase II H",
            "Coarse HNN",
            "Direct",
            "Constrained",
        ],
        title="A   Waveform error across 64 cases",
        xlabel="Mean relative L2 and 95% interval",
    )
    v = read("sensitivity") + read("low_sensitivity") + read("struct_sensitivity")
    for i, k in enumerate(["graph", "secant", "H", "coarse", "constrained"]):
        for j, g in enumerate(["exc", "inh"]):
            r = next(
                x
                for x in v
                if x["name"] == k
                and x["layer"] == "sum"
                and x["gain"] == g
                and x["method"] in ["fd.04", "fd0.04"]
            )
            b.bar(
                i + 0.36 * j - 0.18,
                float(r["ratio"]),
                0.34,
                color=[teal, rust][j],
                label=["Excitation", "Inhibition"][j] if i == 0 else None,
            )
    b.axhline(1, ls=":", color=navy)
    b.set(
        xticks=range(5),
        xticklabels=["Graph", "Secant", "H", "Coarse", "Corrected"],
        ylabel="Sensitivity norm / HNN norm",
        ylim=(0, 1.31),
        title="B   Gain perturbations of ±0.04",
    )
    b.legend(ncol=2, frameon=False, loc="upper left")
    save(fig, "mechanism")
    fig, (a, b) = pair()
    for ax, key, title, models in [
        (
            a,
            "inverse",
            "A   64 candidates, 64 schedules",
            ["prior", "kernel", "C", "B", "H", "graph", "secant"],
        ),
        (
            b,
            "small_inverse",
            "B   16 candidates, 24 schedules",
            ["C", "B", "H", "graph", "coarse", "joint", "constrained"],
        ),
    ]:
        d = read(key)
        for j, k in enumerate(models):
            r = next(x for x in d if x["model"] == k)
            v, l, h = [float(r[x]) for x in ["mae", "lo", "hi"]]
            ax.errorbar(
                v,
                j,
                xerr=[[v - l], [h - v]],
                fmt="o",
                color=teal if k in ("joint", "coarse", "constrained") else navy,
                capsize=3,
            )
        ax.set(
            yticks=range(len(models)),
            yticklabels=models,
            title=title,
            xlabel="Gain MAE and 95% case interval",
            xlim=(0.07, 0.23),
        )
    save(fig, "inverse")
    slides = [
        (
            "recipients",
            "What does a recipient assignment change?",
            "The directed graph predicted only 6% of the RMS change. The corrected solver predicted 90%.",
        ),
        (
            "mechanism",
            "The physical approximation mattered most",
            "Constraining the superficial correction removed a false dependence on deep inhibition.",
        ),
        (
            "inverse",
            "Improving a waveform does not identify both gains",
            "The correction improved traces. Its advantage over the coarse solver for gain recovery was uncertain.",
        ),
    ]
    with PdfPages(base / "Faculty.pdf") as pdf:
        for i, (key, title, line) in enumerate(slides):
            fig = plt.figure(figsize=(13.4, 7.54))
            fig.text(
                0.055,
                0.918,
                f"NEUROOPERATOR    /    PHASE III     •     0{i + 1}",
                color=teal,
                weight="bold",
                size=13,
            )
            fig.text(0.055, 0.816, title, size=25, weight="bold")
            ax = fig.add_axes([0.045, 0.23, 0.91, 0.53])
            ax.imshow(plt.imread(base / f"figures/{key}.png"))
            ax.axis("off")
            fig.text(0.055, 0.13, line, size=14.5)
            fig.text(
                0.055,
                0.068,
                "24-cell HNN circuit    •    Two gains    •    Simulated trials only",
                size=12,
                color=grey,
            )
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
