import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from study import out, read, root

from evaluate import norm

navy = "#183149"
teal = "#007873"
rust = "#ba4928"
gray = "#63758a"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.edgecolor": gray,
        "xtick.color": gray,
        "ytick.color": gray,
        "pdf.fonttype": 42,
        "font.size": 10,
    }
)


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(root / f"figures/{name}.{ext}", dpi=190)
    plt.close(fig)


def pair():
    return plt.subplots(1, 2, figsize=(11.2, 3.55), layout="constrained")


def get(k):
    return list(csv.DictReader((out / f"{k}.csv").open()))


def main():
    fig, (a, b) = pair()
    z = np.load(out / "predictions.npz")
    y = z["truth_test"].sum(1)
    yp = read("perm", 64)[1][:, :, ::2].sum(1)
    case = np.argsort(norm(y - yp) / norm(y))[31]
    for v, c, label in [(y, navy, "Original"), (yp, rust, "Reassigned")]:
        a.plot(v[case] * 1000, color=c, label=label)
    a.set(
        title=f"A   Identical population events, case {case}",
        xlabel="Time (ms)",
        ylabel="Dipole (pA m)",
    )
    a.legend(frameon=False, fontsize=8)
    for i, (v, l, h) in enumerate(
        [(0.72587, 0, 0), (0.31873, 0.27241, 0.37076), (0.12716, 0.10375, 0.15360)]
    ):
        b.bar(i, v, color=[gray, teal, navy][i], width=0.62)
        if i:
            b.errorbar(i, v, yerr=[[v - l], [h - v]], color=navy, capsize=4)
        b.text(i, v / 2, f"{100 * v:.1f}%", color="white", ha="center", weight="bold")
    b.set(
        xticks=[0, 1, 2],
        xticklabels=["Schedule", "Population", "Population\n+ distance"],
        ylabel="Variance / second moment",
        title="B   Variation hidden by the input",
        ylim=(0, 0.82),
    )
    save(fig, "information")
    fig, (a, b) = pair()
    rows = get("scores")
    for name, c in [("C", gray), ("B", teal), ("H", rust)]:
        a.plot(
            [
                float(
                    next(
                        r["rel"] for r in rows if r["model"] == name and r["split"] == k
                    )
                )
                for k in ["test", "late", "double", "high", "fine"]
            ],
            "o-",
            color=c,
            label=name,
        )
    a.set(
        xticks=range(5),
        xticklabels=["ID", "Late", "Double", "High gain", "Fine"],
        title="A   Transfer of fitted models",
        ylabel="Mean relative L2",
    )
    a.legend(ncol=3, frameon=False, loc="lower center")
    a.set_ylim(0.49, 1.04)
    for i, k in enumerate(["oldA", "A", "C", "B", "H"]):
        r = next(r for r in rows if r["model"] == k and r["split"] == "test")
        v, l, h = [float(r[j]) for j in ["rel", "lo", "hi"]]
        b.errorbar(v, i, xerr=[[v - l], [h - v]], fmt="o", color=navy, capsize=4)
    b.set(
        yticks=range(5),
        yticklabels=[
            "Phase I fixed",
            "A   Fixed",
            "C   Nominal",
            "B   Events",
            "H   Hybrid",
        ],
        xlabel="Mean relative L2 with case intervals",
        title="B   Independent evaluation, 64 settings",
    )
    save(fig, "forward")
    fig, (a, b) = pair()
    for k, c in [("A", navy), ("B", teal), ("C", gray), ("H", rust)]:
        for mark, method in [("o", "adaptive"), ("x", "constant")]:
            r = next(
                r
                for r in get("intervals")
                if r["task"] == k
                and r["level"] == "0.9"
                and r["split"] == "test"
                and r["method"] == method
            )
            a.scatter(
                1000 * float(r["width"]),
                float(r["coverage"]),
                s=55,
                marker=mark,
                color=c,
            )
            a.annotate(
                k,
                (1000 * float(r["width"]), float(r["coverage"])),
                xytext=(6, 0),
                textcoords="offset points",
            )
    a.axhline(0.9, color=gray, ls=":")
    a.set(
        xlabel="Mean full width (pA m)",
        ylabel="Whole-trace coverage",
        title="A   Adaptive (circle) and constant (×)",
        ylim=(0.74, 1.01),
        xlim=(7, 22),
    )
    for i, k in enumerate(["hnn", "A", "B", "C", "H"]):
        r = next(r for r in get("inverse") if r["model"] == k and r["mode"] == "sum")
        for j, (f, c) in enumerate([("a", teal), ("b", rust)]):
            b.bar(
                i - 0.17 + 0.34 * j,
                float(r[f]),
                width=0.32,
                color=c,
                label=["Excitation", "Inhibition"][j] if not i else None,
            )
    b.set(
        xticks=range(5),
        xticklabels=["HNN", "A", "B", "C", "H"],
        ylabel="Gain MAE",
        title="B   Recovery at one fixed event schedule",
        ylim=(0, 0.31),
    )
    b.legend(frameon=False, ncol=2, loc="upper left")
    save(fig, "inference")
    with PdfPages(root / "Faculty.pdf") as pdf:
        for i, (name, title, caption) in enumerate(
            [
                (
                    "information",
                    "Which events does a cortical surrogate need?",
                    "Changing the recipient cells changes the dipole even when population event counts agree.",
                ),
                (
                    "forward",
                    "Conditioning helps single trials",
                    "B improves on nominal C. Hybrid H loses accuracy when the same filters span half the time.",
                ),
                (
                    "inference",
                    "A better waveform can still mislead inference",
                    "With one fixed event schedule H improved waveforms over B, yet gain recovery worsened.",
                ),
            ]
        ):
            fig = plt.figure(figsize=(13.6, 7.65))
            fig.text(
                0.06,
                0.92,
                f"NEUROOPERATOR    /    PHASE II      +      0{i + 1}",
                color=teal,
                size=13,
                weight="bold",
            )
            fig.text(0.06, 0.82, title, size=25, weight="bold")
            ax = fig.add_axes([0.04, 0.23, 0.92, 0.53])
            ax.imshow(plt.imread(root / f"figures/{name}.png"))
            ax.axis("off")
            fig.text(0.06, 0.13, caption, size=15)
            fig.text(
                0.06,
                0.06,
                "24-cell HNN model    •    Two conductance gains    •    Synthetic observations only",
                color=gray,
                size=11,
            )
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
