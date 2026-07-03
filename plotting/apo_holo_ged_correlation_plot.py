"""
Correlation between apo/holo binding-site GED and apo/holo RMSD.

For each apo/holo pair this asks whether the binding-site graph-edit-distance
(GED, a topological measure of how the binding-site graph rearranges) tracks the
apo→holo backbone RMSD (a geometric measure of conformational change). It makes
a single scatter (one point per pair) with an OLS trend line and reports /
annotates the Spearman ρ and p-value.

GED is keyed by holo PDB id (see apo_holo_agreement_plot.py); RMSD is keyed by
apo PDB id (data_csvs/apo-all-gerna-final_max_identities_rmsd.csv). The two are
joined through the apo→holo pair mapping below.

By default the raw binding-site GED is used. Flags:
  --normalize  use node-normalized GED (ged / nodes_holo) instead of raw GED.
  --one-hop    use the 1-hop binding-site GED instead of the binding-site-only GED.

Usage:
    python apo_holo_ged_correlation_plot.py
    python apo_holo_ged_correlation_plot.py --normalize --format png
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy import stats

try:
    from adjustText import adjust_text
    _HAVE_ADJUSTTEXT = True
except ImportError:  # optional; fall back to static labels
    _HAVE_ADJUSTTEXT = False


# apo→holo pair mapping (from apo_holo_agreement_plot.py)
APO_HOLO_PDBS = [
    {"apo": "7k00", "holo": "3cpw"},
    {"apo": "6wjr", "holo": "5kx9"},
    {"apo": "5e54", "holo": "5swe"},
    {"apo": "6vuh", "holo": "6vui"},
    {"apo": "3d0x", "holo": "3d0u"},
    {"apo": "8f4o", "holo": "2gdi"},
    {"apo": "3iqp", "holo": "3iqn"},
    {"apo": "2gcs", "holo": "2z74"},
    {"apo": "6xjz", "holo": "6xjq"},
    {"apo": "6dnr", "holo": "6ck5"},
    {"apo": "6ues", "holo": "6uet"},
    {"apo": "6wll", "holo": "3p49"},
    {"apo": "7kd1", "holo": "6q57"},
    {"apo": "8d29", "holo": "8d28"},
    {"apo": "8tkj", "holo": "8t5o"},
]

# Binding-site GED (keyed by holo PDB id) — from apo_holo_agreement_plot.py
# BINDING_SITE_GED = {
#     "5swe": {"ged": 4.0,  "edges_holo": 10, "edges_apo": 10, "nodes_holo": 7,  "nodes_apo": 7},
#     "6vui": {"ged": 22.0, "edges_holo": 24, "edges_apo": 24, "nodes_holo": 10, "nodes_apo": 10},
#     "3d0u": {"ged": 2.0,  "edges_holo": 12, "edges_apo": 10, "nodes_holo": 8,  "nodes_apo": 8},
#     "2gdi": {"ged": 8.0,  "edges_holo": 16, "edges_apo": 16, "nodes_holo": 12, "nodes_apo": 12},
#     "3iqn": {"ged": 32.0, "edges_holo": 24, "edges_apo": 24, "nodes_holo": 14, "nodes_apo": 14},
#     "2z74": {"ged": 0.0,  "edges_holo": 4,  "edges_apo": 4,  "nodes_holo": 5,  "nodes_apo": 5},
#     "6xjq": {"ged": 0.0,  "edges_holo": 14, "edges_apo": 14, "nodes_holo": 7,  "nodes_apo": 7},
#     "6ck5": {"ged": 14.0, "edges_holo": 16, "edges_apo": 14, "nodes_holo": 12, "nodes_apo": 12},
#     "5kx9": {"ged": 0.0,  "edges_holo": 8,  "edges_apo": 8,  "nodes_holo": 9,  "nodes_apo": 9},
# }
BINDING_SITE_GED = {
        "5swe": {"ged": 4.0,  "edges_holo": 10, "edges_apo": 10, "nodes_holo": 7,  "nodes_apo": 7},
        "6vui": {"ged": 4.0, "edges_holo": 24, "edges_apo": 24, "nodes_holo": 10, "nodes_apo": 10},
        "3d0u": {"ged": 2.0,  "edges_holo": 12, "edges_apo": 10, "nodes_holo": 8,  "nodes_apo": 8},
        "2gdi": {"ged": 0.0,  "edges_holo": 16, "edges_apo": 16, "nodes_holo": 12, "nodes_apo": 12},
        "3iqn": {"ged": 30.0, "edges_holo": 24, "edges_apo": 24, "nodes_holo": 14, "nodes_apo": 14},
        "2z74": {"ged": 0.0,  "edges_holo": 4,  "edges_apo": 4,  "nodes_holo": 5,  "nodes_apo": 5},
        "6xjq": {"ged": 0.0,  "edges_holo": 14, "edges_apo": 14, "nodes_holo": 7,  "nodes_apo": 7},
        "6ck5": {"ged": 10.0, "edges_holo": 16, "edges_apo": 14, "nodes_holo": 12, "nodes_apo": 12},
        "5kx9": {"ged": 0.0,  "edges_holo": 8,  "edges_apo": 8,  "nodes_holo": 9,  "nodes_apo": 9},
    }

# 1-hop binding-site GED (keyed by holo PDB id) — from apo_holo_agreement_plot.py
ONE_HOP_GED = {
    "5kx9": {"ged": 58.0,  "edges_holo": 34, "edges_apo": 34, "nodes_holo": 20, "nodes_apo": 20},
    "5swe": {"ged": 53.0,  "edges_holo": 34, "edges_apo": 34, "nodes_holo": 15, "nodes_apo": 15},
    "6vui": {"ged": 4.0,   "edges_holo": 48, "edges_apo": 48, "nodes_holo": 18, "nodes_apo": 18},
    "3d0u": {"ged": 82.0,  "edges_holo": 48, "edges_apo": 46, "nodes_holo": 20, "nodes_apo": 20},
    "2gdi": {"ged": 98.0, "edges_holo": 62, "edges_apo": 56, "nodes_holo": 29, "nodes_apo": 28},
    "3iqn": {"ged": 103.0,  "edges_holo": 60, "edges_apo": 58, "nodes_holo": 24, "nodes_apo": 24},
    "2z74": {"ged": 33.0,  "edges_holo": 18, "edges_apo": 22, "nodes_holo": 12, "nodes_apo": 13},
    "6xjq": {"ged": 18.0,  "edges_holo": 32, "edges_apo": 30, "nodes_holo": 12, "nodes_apo": 12},
    "6ck5": {"ged": 86.0,  "edges_holo": 56, "edges_apo": 50, "nodes_holo": 26, "nodes_apo": 25},
}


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
        # High-resolution output for print/journal use (PDF is vector; this also
        # covers any rasterized elements and the PNG fallback).
        "savefig.dpi": 600,
        "figure.dpi": 600,
    })


def load_rmsd_by_apo(csv_path):
    """apo PDB id -> apo→holo RMSD (Å), from the max-identities/rmsd CSV."""
    df = pd.read_csv(csv_path)
    df["apo_pdb"] = df["test_id"].str[:4]
    return {row.apo_pdb: float(row.rmsd) for row in df.itertuples(index=False)}


def _ged_value(entry, normalize):
    return entry["ged"] / entry["nodes_holo"] if normalize else entry["ged"]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--normalize", action="store_true",
                    help="Use node-normalized GED (ged / nodes_holo) instead of raw GED.")
    ap.add_argument("--one-hop", action="store_true",
                    help="Use the 1-hop binding-site GED instead of binding-site-only GED.")
    ap.add_argument("--rmsd-csv", default=os.path.join(
        here, "data_csvs", "apo-all-gerna-final_max_identities_rmsd.csv"))
    ap.add_argument("--out-dir", default=os.path.join(here, "figures", "apo_holo_ged_correlation"))
    ap.add_argument("--format", default="pdf", help="figure format (pdf, png, ...)")
    args = ap.parse_args()

    set_nature_rcparams()

    ged_table = ONE_HOP_GED if args.one_hop else BINDING_SITE_GED
    holo_to_apo = {p["holo"]: p["apo"] for p in APO_HOLO_PDBS}
    rmsd_by_apo = load_rmsd_by_apo(args.rmsd_csv)

    # Join GED (holo-keyed) with RMSD (apo-keyed) through the apo/holo mapping.
    holo_ids, apo_ids, ged_vals, rmsd_vals = [], [], [], []
    for holo, entry in ged_table.items():
        apo = holo_to_apo.get(holo)
        if apo is None or apo not in rmsd_by_apo:
            continue
        holo_ids.append(holo)
        apo_ids.append(apo)
        ged_vals.append(_ged_value(entry, args.normalize))
        rmsd_vals.append(rmsd_by_apo[apo])

    ged = np.array(ged_vals)
    rmsd = np.array(rmsd_vals)
    n = len(ged)

    ged_kind = ("1-hop " if args.one_hop else "") + (
        "normalized GED" if args.normalize else "GED")
    rho, rho_p = stats.spearmanr(ged, rmsd)
    pearson_r, pearson_p = stats.pearsonr(ged, rmsd)
    slope, intercept, r_value, p_value, _ = stats.linregress(ged, rmsd)

    print(f"Binding-site {ged_kind} vs apo→holo RMSD ({n} apo/holo pairs)")
    print(f"  Spearman rho = {rho:.3f}, p = {rho_p:.3e}")
    print(f"  Pearson  r   = {pearson_r:.3f}, p = {pearson_p:.3e}")
    print(f"  OLS: slope = {slope:.3f}, R^2 = {r_value**2:.3f}, p = {p_value:.3e}")

    # --- plot ---
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.scatter(ged, rmsd, s=70, color="#0072B2", edgecolors="black", linewidth=1.0,
               zorder=3, label=f"apo/holo pair (n = {n})")

    # OLS trend line (visual guide); Spearman stats live in its legend label.
    x_line = np.linspace(ged.min(), ged.max(), 100)
    ax.plot(x_line, slope * x_line + intercept, color="black", linestyle="--",
            linewidth=1.5, alpha=0.8, zorder=2,
            label=f"OLS fit\nSpearman ρ = {rho:.2f} (p = {rho_p:.2g})")

    # Per-point holo PDB labels with a white halo for legibility.
    outline = [pe.withStroke(linewidth=2.5, foreground="white")]
    texts = [ax.text(ged[i], rmsd[i], holo_ids[i], fontsize=9, zorder=4, path_effects=outline)
             for i in range(n)]
    if _HAVE_ADJUSTTEXT:
        adjust_text(texts, ax=ax,
                    arrowprops=dict(arrowstyle="-", color="black", alpha=0.6, lw=0.8))

    # Pad the axes so matplotlib's "best" legend placement has empty room and the
    # legend does not overlap the data points.
    ax.margins(0.12)
    axis_kind = ("1-hop " if args.one_hop else "") + (
        "normalized GED" if args.normalize else "GED")
    ax.set_xlabel(f"Binding-site {axis_kind}")
    ax.set_ylabel("Apo→holo RMSD (Å)")
    ax.set_title("Apo–holo GED vs RMSD")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    os.makedirs(args.out_dir, exist_ok=True)
    slug = "ged_norm" if args.normalize else "ged_raw"
    if args.one_hop:
        slug = "1hop_" + slug
    out_path = os.path.join(args.out_dir, f"apo_holo_ged_vs_rmsd_{slug}.{args.format}")
    fig.savefig(out_path, dpi=600, bbox_inches="tight", transparent=True)
    print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
