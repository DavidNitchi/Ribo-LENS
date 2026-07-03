"""
Per-metric plots of pooling-model performance vs. number of pooling steps, with a
flat GerNA-Bind reference line.

Reads ``data_csvs/GERNA_step_sweep_metrics.csv`` (one row per greedy pooling step,
with ``{metric}_mean`` / ``{metric}_std`` columns produced by
extract_ranking_test_perf.aggregate_and_save_metrics) and makes one figure per
performance metric:
  * a LENS line showing mean ± 1 std across seeds as the pooling depth grows,
  * a dashed horizontal line at the GerNA-Bind mean for that metric.

Every figure uses the SAME 0–1 y-axis and identical dimensions so the panels can be
lined up side by side. A combined strip of all metrics is also written.

GerNA-Bind means are taken verbatim from main_benchmark_plot.py.

Usage:
    python step_sweep_vs_gernabind_plot.py
    python step_sweep_vs_gernabind_plot.py --csv <path> --out-dir <dir> --format png
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- colours (Okabe-Ito, consistent with the other manuscript figures) ---
LENS_COLOR = "#0072B2"   # Blue
GB_COLOR = "#E69F00"     # Orange
LENS_NAME = "Ribo-LENS"

# (csv column prefix, display name, GerNA-Bind mean) — means verbatim from
# main_benchmark_plot.py: gernabind_mean = [0.321, 0.397, 0.338, 0.365, 0.270]
METRICS = [
    ("mcc", "MCC", 0.321),
    ("precision", "Precision", 0.397),
    ("recall", "Recall", 0.338),
    ("f1", "F1", 0.365),
    ("auprc", "AUPRC", 0.270),
]


def set_nature_rcparams():
    """Matplotlib defaults aligned with Nature formatting (matches sibling scripts)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_metric_vs_steps(df, col, display, gb_mean, ax=None,
                         show_legend=True, show_ylabel=True, out_path=None):
    """One panel: LENS mean±std vs pooling step + flat GerNA-Bind reference.

    Fixed 0–1 y-axis so panels are directly comparable / line-up-able.
    """
    steps = df["step"].to_numpy()
    mean = df[f"{col}_mean"].to_numpy()
    std = df[f"{col}_std"].to_numpy()

    if ax is None:
        fig, ax = plt.subplots(figsize=(3.2, 3.0))
    else:
        fig = ax.figure

    # GerNA-Bind flat reference (drawn first so the LENS line sits on top)
    ax.axhline(gb_mean, color=GB_COLOR, ls="--", lw=2.0, zorder=2, label="GerNA-Bind")

    # LENS pooling performance with a ±1 std band
    ax.fill_between(steps, mean - std, mean + std, color=LENS_COLOR,
                    alpha=0.20, lw=0, zorder=2)
    ax.plot(steps, mean, "-o", color=LENS_COLOR, lw=2.0, ms=6,
            mec="black", mew=1.0, zorder=3, label=LENS_NAME)

    # Shared, comparable axes
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(steps.min(), steps.max())
    ax.set_xticks(steps)
    ax.set_xlabel("Pooling steps")
    if show_ylabel:
        ax.set_ylabel("Score")
    ax.set_title(display)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if show_legend:
        ax.legend(loc="lower right", frameon=True)

    if out_path:
        fig.savefig(out_path, dpi=300, bbox_inches="tight", transparent=True)
        print(f"Saved {out_path}")
    return ax


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv",
                    default=os.path.join(here, "data_csvs", "GERNA_step_sweep_metrics.csv"))
    ap.add_argument("--out-dir", default=os.path.join(here, "figures", "step_sweep"))
    ap.add_argument("--format", default="pdf", help="figure format (pdf, png, svg, ...)")
    args = ap.parse_args()

    set_nature_rcparams()
    df = pd.read_csv(args.csv)
    os.makedirs(args.out_dir, exist_ok=True)

    # --- one self-contained figure per metric (identical size & 0–1 axis) ---
    for col, display, gb in METRICS:
        fig, ax = plt.subplots(figsize=(3.2, 3.0))
        plot_metric_vs_steps(
            df, col, display, gb, ax=ax, show_legend=True, show_ylabel=True,
            out_path=os.path.join(args.out_dir, f"step_sweep_{col}.{args.format}"))
        plt.close(fig)

    # --- combined strip (all metrics in a row, shared y-axis) ---
    n = len(METRICS)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.0), sharey=True)
    for i, (col, display, gb) in enumerate(METRICS):
        plot_metric_vs_steps(df, col, display, gb, ax=axes[i],
                             show_legend=(i == 0), show_ylabel=(i == 0))
    fig.tight_layout()
    combined = os.path.join(args.out_dir, f"step_sweep_all_metrics.{args.format}")
    fig.savefig(combined, dpi=300, bbox_inches="tight", transparent=True)
    print(f"Saved {combined}")
    plt.close(fig)


if __name__ == "__main__":
    main()
