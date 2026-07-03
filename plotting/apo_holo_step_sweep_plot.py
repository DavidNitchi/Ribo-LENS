"""
Apo vs Holo test-set performance across greedy pooling steps.

Two stages:
  1. Aggregate the per-step ``test_greedy_sweep`` metrics of the 6 Apo runs and the
     6 Holo runs in ``train_bce_sweep/`` (``TESTING_APO_*`` / ``TESTING_HOLO_*``)
     into one tidy CSV (mean/std across seeds per step) — reusing the shared
     parsers in extract_ranking_test_perf.
  2. Make one line-plot-with-error-bars per metric comparing Apo vs Holo as the
     pooling depth grows, plus a combined strip. Same 0–1 y-axis on every panel.

Apo/Holo use teal/wine — colours not used in the other manuscript figures, to
avoid confusion.

Usage:
    python apo_holo_step_sweep_plot.py
    python apo_holo_step_sweep_plot.py --sweep-dir ../train_bce_sweep --format png
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_ranking_test_perf import (  # noqa: E402
    extract_greedy_sweep_records,
    summarize_sweep_records,
)

# (csv column prefix, display name) for the performance metrics to plot
METRICS = [
    ("mcc", "MCC"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
    ("auprc", "AUPRC"),
]

# Distinct, colourblind-safe colours NOT used in the other figures (Tol muted).
TESTSET_STYLE = {
    "apo":  {"color": "#44AA99", "label": "Apo",  "marker": "o"},   # teal
    "holo": {"color": "#882255", "label": "Holo", "marker": "s"},   # wine
}
TESTSET_ORDER = ["apo", "holo"]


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


# ---------------------------------------------------------------------------
# Stage 1: aggregate Apo / Holo per-step metrics into a CSV
# ---------------------------------------------------------------------------

def build_apo_holo_csv(sweep_dir, out_csv):
    """Aggregate per-step test_greedy_sweep metrics (mean/std over seeds) per set."""
    frames = []
    for tag in ("APO", "HOLO"):
        files = sorted(glob.glob(os.path.join(sweep_dir, f"TESTING_{tag}_*_summary.json")))
        if not files:
            raise FileNotFoundError(f"No TESTING_{tag}_* files in {sweep_dir}")
        records = []
        for f in files:
            with open(f) as fh:
                data = json.load(fh)
            steps, _ = extract_greedy_sweep_records(data, prefix="test")
            records.extend(steps)
        summary = summarize_sweep_records(records, "step").reset_index()
        summary.insert(0, "test_set", tag.lower())
        summary["n_seeds"] = len(files)
        frames.append(summary)
        print(f"  {tag}: aggregated {len(files)} runs, steps {sorted(summary['step'])}")

    df = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")
    return df


# ---------------------------------------------------------------------------
# Stage 2: plot
# ---------------------------------------------------------------------------

def plot_metric(df, col, display, ax=None, show_legend=True, show_ylabel=True,
                out_path=None):
    """One panel: Apo vs Holo mean±std vs pooling step, fixed 0–1 y-axis."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.2, 3.0))
    else:
        fig = ax.figure

    all_steps = np.sort(df["step"].unique())
    for ts in TESTSET_ORDER:
        sub = df[df["test_set"] == ts].sort_values("step")
        st = TESTSET_STYLE[ts]
        ax.errorbar(
            sub["step"], sub[f"{col}_mean"], yerr=sub[f"{col}_std"],
            fmt=f"-{st['marker']}", color=st["color"], ecolor=st["color"],
            lw=2.0, ms=6, mec="black", mew=1.0,
            capsize=3, capthick=1.2, elinewidth=1.2,
            zorder=3, label=st["label"],
        )

    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(all_steps.min(), all_steps.max())
    ax.set_xticks(all_steps)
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
    repo_root = os.path.dirname(here)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-dir", default=os.path.join(repo_root, "train_bce_sweep"))
    ap.add_argument("--csv", default=os.path.join(here, "data_csvs",
                                                  "APO_HOLO_step_sweep_metrics.csv"))
    ap.add_argument("--out-dir", default=os.path.join(here, "figures", "apo_holo_step_sweep"))
    ap.add_argument("--format", default="pdf", help="figure format (pdf, png, ...)")
    args = ap.parse_args()

    set_nature_rcparams()

    # --- stage 1: build the CSV ---
    df = build_apo_holo_csv(args.sweep_dir, args.csv)

    # --- stage 2: plots ---
    os.makedirs(args.out_dir, exist_ok=True)
    for col, display in METRICS:
        fig, ax = plt.subplots(figsize=(3.2, 3.0))
        plot_metric(df, col, display, ax=ax, show_legend=True, show_ylabel=True,
                    out_path=os.path.join(args.out_dir, f"apo_holo_{col}.{args.format}"))
        plt.close(fig)

    n = len(METRICS)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.0), sharey=True)
    for i, (col, display) in enumerate(METRICS):
        plot_metric(df, col, display, ax=axes[i],
                    show_legend=(i == 0), show_ylabel=(i == 0))
    fig.tight_layout()
    combined = os.path.join(args.out_dir, f"apo_holo_all_metrics.{args.format}")
    fig.savefig(combined, dpi=300, bbox_inches="tight", transparent=True)
    print(f"Saved {combined}")
    plt.close(fig)


if __name__ == "__main__":
    main()
