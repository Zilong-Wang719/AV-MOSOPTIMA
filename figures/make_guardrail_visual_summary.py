from __future__ import annotations

import csv
import math
import os
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCAL_DEPS = ROOT / ".python_deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))
MPL_CACHE = Path(os.environ.get("MPLCONFIGDIR", Path(tempfile.gettempdir()) / "avmo_mpl_cache"))
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_CACHE)
XDG_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path(tempfile.gettempdir()) / "avmo_xdg_cache"))
XDG_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["XDG_CACHE_HOME"] = str(XDG_CACHE)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


FIG_DIR = ROOT / "figures"
GUARDRAIL_CSV = ROOT / "Result" / "avmo" / "guardrail_benchmark.csv"
ABLATION_CSV = ROOT / "Result" / "avmo" / "avpp_guardrail_ablation.csv"


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        return {row["method"]: row for row in csv.DictReader(f)}


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def main() -> None:
    guard = read_rows(GUARDRAIL_CSV)
    ablate = read_rows(ABLATION_CSV)

    scatter_rows = [
        ("A/B-Holm", guard["A/B-Holm-final"], True, False),
        ("PSI", guard["PSI-full-final"], True, False),
        ("AV-EB-G", guard["AV-EB-Guardrail"], True, False),
        ("AV++", ablate["AV-MO-SOPTIMA++"], True, False),
        ("Nominal$^\\dagger$", guard["Nominal-peeking"], False, False),
        ("Pareto-UCB$^\\dagger$", guard["Pareto-UCB-stability"], False, True),
    ]
    ablation_order = [
        ("AV-EB\nArm", "AV-EB-Arm"),
        ("Contrast", "AV-Contrast"),
        ("Contrast\n+Bneck", "AV-Contrast+Bottleneck"),
        ("AV++", "AV-MO-SOPTIMA++"),
    ]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    blue = "#2f6db3"
    orange = "#d9822b"
    green = "#59a14f"
    red = "#c62828"

    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.15, 2.55),
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )

    # Panel A: safety-efficiency scatter.
    offsets = {
        "A/B-Holm": (-16, 12),
        "PSI": (-14, -18),
        "AV-EB-G": (10, -18),
        "AV++": (10, 4),
        "Nominal$^\\dagger$": (16, 8),
        "Pareto-UCB$^\\dagger$": (16, -20),
    }
    for label, row, valid, has_violation in scatter_rows:
        x = f(row, "avg_samples") / 1000.0
        y = f(row, "bad_exposure")
        marker = "o" if valid else "^"
        color = blue if valid else orange
        edge = red if has_violation else "black"
        lw = 1.4 if has_violation else 0.5
        size = 58 if label == "AV++" else 46
        ax.scatter(
            x,
            y,
            s=size,
            marker=marker,
            facecolor=color,
            edgecolor=edge,
            linewidth=lw,
            zorder=3,
        )
        dx, dy = offsets[label]
        ax.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "0.35"},
            ha="left" if dx > 0 else "right",
            va="center",
        )

    ax.set_xscale("log")
    ax.set_xlim(0.22, 80)
    ax.set_ylim(0.0, 0.9)
    ax.set_xticks([0.3, 1, 10, 50])
    ax.set_xticklabels(["0.3", "1", "10", "50"])
    ax.set_xlabel("Samples to decision (thousands, log scale)")
    ax.set_ylabel("Bad-arm exposure")
    ax.set_title("(a) Safety--efficiency trade-off")
    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.65)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=blue, markeredgecolor="black", markersize=6, label="valid cert."),
            Line2D([0], [0], marker="^", color="w", markerfacecolor=orange, markeredgecolor="black", markersize=6, label="diagnostic"),
            Line2D([0], [0], marker="^", color="w", markerfacecolor=orange, markeredgecolor=red, markeredgewidth=1.4, markersize=6, label="violation"),
        ],
        loc="lower left",
        frameon=True,
        borderpad=0.35,
    )

    # Panel B: ablation grouped bars.
    xs = list(range(len(ablation_order)))
    samples = [f(ablate[key], "avg_samples") / 1000.0 for _, key in ablation_order]
    bad = [f(ablate[key], "bad_exposure") for _, key in ablation_order]
    width = 0.34
    bars1 = ax2.bar([x - width / 2 for x in xs], samples, width, color=blue)
    ax2.set_ylabel("Samples (thousands)", color=blue)
    ax2.tick_params(axis="y", labelcolor=blue)
    ax2.set_ylim(0, 55)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([name for name, _ in ablation_order])
    ax2.set_title("(b) Component ablation")
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.65)

    ax2b = ax2.twinx()
    bars2 = ax2b.bar([x + width / 2 for x in xs], bad, width, color=green)
    ax2b.set_ylabel("Bad-arm exposure", color=green)
    ax2b.tick_params(axis="y", labelcolor=green)
    ax2b.set_ylim(0, 0.9)

    for bar, val in zip(bars1, samples):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=blue,
        )
    for bar, val in zip(bars2, bad):
        ax2b.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=green,
        )

    ax2.legend(
        handles=[Patch(facecolor=blue, label="Samples (k)"), Patch(facecolor=green, label="BadExposure")],
        loc="upper right",
        frameon=True,
        borderpad=0.35,
    )

    fig.tight_layout(w_pad=2.0)
    out_pdf = FIG_DIR / "guardrail_visual_summary.pdf"
    out_png = FIG_DIR / "guardrail_visual_summary.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png)
    print(f"Saved {out_pdf}")
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
