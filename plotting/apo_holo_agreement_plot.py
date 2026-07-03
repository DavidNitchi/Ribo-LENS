import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from adjustText import adjust_text
from scipy import stats


def set_nature_rcparams():
    """Sets matplotlib defaults to align with Nature formatting guidelines."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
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


def plot_holo_apo_delta_panel(
    delta_records,
    x_key: str,
    x_label: str,
    metric_name: str = "MCC",
    point_color: str = "#0072B2",
    color_by: str = None,
    cmap: str = "viridis",
    show_trend_line: bool = True,
    use_absolute: bool = True,
    output_file: str = None,
    ax=None,
):
    """
    Scatter of (Holo - Apo) MCC delta vs an arbitrary per-pair x value.

    delta_records: iterable of dicts with keys
        'apo', 'holo'        — PDB IDs (for label)
        x_key                — the x-axis value (e.g. 'ged_norm', 'max_identity', 'rmsd')
        'delta_mean'         — mean delta on y
        'delta_std'          — std of delta across seeds (None / NaN → no error bar)
        'seed_deltas'        — list of per-seed delta values (optional, used for trend fit)
        'holo_mean_mcc' / 'apo_mean_mcc' — per-pair mean MCC (optional, used for color_by)

    color_by: None (solid color), "holo_mcc", or "apo_mcc".
    show_trend_line: OLS fit on per-seed observations (falls back to means if absent),
        with Spearman ρ on per-pair means reported in stdout and the legend.
    """
    apo_ids, holo_ids = [], []
    x, y, yerr = [], [], []
    color_vals, all_seed_x, all_seed_y = [], [], []
    for r in delta_records:
        xv = r.get(x_key, np.nan)
        if not np.isfinite(xv) or not np.isfinite(r["delta_mean"]):
            continue
        apo_ids.append(r["apo"])
        holo_ids.append(r["holo"])
        x.append(xv)

        # When use_absolute, take |Δ| per seed, then summarize — this is the
        # "magnitude of apo/holo disagreement" framing the regressors should predict.
        seed_deltas = np.asarray(r.get("seed_deltas", []), dtype=float)
        if use_absolute:
            seed_y_vals = np.abs(seed_deltas) if seed_deltas.size else np.array([abs(r["delta_mean"])])
        else:
            seed_y_vals = seed_deltas if seed_deltas.size else np.array([r["delta_mean"]])

        y.append(float(seed_y_vals.mean()))
        if seed_y_vals.size > 1:
            yerr.append(float(seed_y_vals.std(ddof=1)))
        else:
            yerr.append(np.nan)

        if color_by == "holo_mcc":
            color_vals.append(r.get("holo_mean_mcc", np.nan))
        elif color_by == "apo_mcc":
            color_vals.append(r.get("apo_mean_mcc", np.nan))

        for v in seed_y_vals:
            all_seed_x.append(xv)
            all_seed_y.append(float(v))

    x = np.array(x)
    y = np.array(y)
    yerr = np.array(yerr)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure

    # Reference line: y = 0 means apo/holo perform identically (or |Δ| = 0).
    zero_label = r"$|\Delta| = 0$" if use_absolute else r"$\Delta = 0$"
    ax.axhline(y=0, color="grey", linestyle="--", linewidth=1.2, alpha=0.8, zorder=1,
               label=zero_label)

    # Error bars (only where std is finite and > 0)
    valid_err = np.isfinite(yerr) & (yerr > 0)
    if valid_err.any():
        ax.errorbar(
            x[valid_err], y[valid_err], yerr=yerr[valid_err],
            fmt="none", ecolor="black", capsize=3, linewidth=1.2, zorder=2,
        )

    # --- Scatter (optionally colored by holo/apo MCC) ---
    color_arr = np.array(color_vals) if color_vals else None
    if color_arr is not None and np.isfinite(color_arr).any():
        norm = mcolors.Normalize(
            vmin=float(np.nanmin(color_arr)),
            vmax=float(np.nanmax(color_arr)),
        )
        sc = ax.scatter(x, y, c=color_arr, cmap=cmap, norm=norm,
                        s=70, edgecolors="black", linewidth=1.0, zorder=3)
        cbar_label = f"Holo {metric_name}" if color_by == "holo_mcc" else f"Apo {metric_name}"
        cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.03)
        cb.set_label(cbar_label)
        cb.outline.set_linewidth(1.2)
    else:
        ax.scatter(x, y, color=point_color, s=70, edgecolors="black",
                   linewidth=1.0, zorder=3)

    # --- Trend line + correlation stats ---
    if show_trend_line and len(x) >= 3:
        # OLS on per-seed observations (falls back to means if seed_deltas missing)
        if all_seed_x:
            fit_x = np.array(all_seed_x)
            fit_y = np.array(all_seed_y)
            fit_basis = f"per-seed (n={len(fit_x)})"
        else:
            fit_x, fit_y = x, y
            fit_basis = f"per-pair means (n={len(fit_x)})"

        slope, intercept, r_value, p_value, _ = stats.linregress(fit_x, fit_y)
        rho, rho_p = stats.spearmanr(x, y)
        pearson_r, pearson_p = stats.pearsonr(x, y)

        y_kind = "|Δ|" if use_absolute else "Δ"
        print(f"\n[{x_key}, y={y_kind}] Correlation summary")
        print(f"  OLS fit ({fit_basis}): slope={slope:.3f}, R²={r_value**2:.3f}, p={p_value:.3e}")
        print(f"  Spearman ρ on means: {rho:.3f}, p={rho_p:.3e}")
        print(f"  Pearson r on means:  {pearson_r:.3f}, p={pearson_p:.3e}")

        x_line = np.linspace(x.min(), x.max(), 100)
        beta_char = "β"
        ax.plot(x_line, slope * x_line + intercept,
                color="black", linewidth=1.5, linestyle="--", alpha=0.8, zorder=2,
                label=f"OLS ({beta_char}: {slope:.2f})")

    # PDB pair labels with white halo for legibility
    text_outline = [pe.withStroke(linewidth=2.5, foreground="white")]
    texts = [
        ax.text(x[i], y[i], f"{holo_ids[i]}/{apo_ids[i]}",
                fontsize=9, zorder=4, path_effects=text_outline)
        for i in range(len(x))
    ]
    adjust_text(texts, ax=ax,
                arrowprops=dict(arrowstyle="-", color="black", alpha=0.6, lw=0.8))

    ax.set_xlabel(x_label)
    if use_absolute:
        ax.set_ylabel(f"|Holo − Apo {metric_name}|")
    else:
        ax.set_ylabel(f"Holo − Apo {metric_name}")
    ax.set_title("")

    ax.legend(loc="best", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches="tight", transparent=True)
        print(f"Saved figure to {output_file}")

    return ax


def _load_per_seed_step3(pattern):
    """Load all per-seed TESTING summaries matching pattern; return list of
    dicts keyed by structure → mcc at 3 pooling steps."""
    files = sorted(glob.glob(pattern))
    if not files:
        # Fall back to a project-root relative path
        files = sorted(glob.glob(os.path.join("..", pattern)))
    print(f"Found {len(files)} files for pattern {pattern}")

    per_seed = []
    for path in files:
        with open(path) as fp:
            summary = json.load(fp)
        step3 = summary["test_greedy_sweep"]["per_structure"].get("3", {})
        per_seed.append({struct: m["mcc"] for struct, m in step3.items()})
    return per_seed


def compute_delta_records(apo_holo_pdbs, ged_data,
                          apo_per_seed, holo_per_seed,
                          apo_extras=None):
    """For each apo/holo pair, compute per-seed deltas (holo − apo) and
    summarize mean + std across the matched seed runs.

    apo_extras: optional dict[apo_pdb -> dict of extra columns]. Each key/value
        pair is attached to the record (used to attach max_identity, rmsd, ...).
    """
    # Assume seed file ordering matches between APO and HOLO globs.
    n_seeds = min(len(apo_per_seed), len(holo_per_seed))
    apo_extras = apo_extras or {}

    records = []
    for pair in apo_holo_pdbs:
        apo_id, holo_id = pair["apo"], pair["holo"]
        if holo_id not in ged_data:
            continue

        deltas, apo_seed_mccs, holo_seed_mccs = [], [], []
        for s in range(n_seeds):
            apo_scores = apo_per_seed[s]
            holo_scores = holo_per_seed[s]
            if apo_id not in apo_scores or holo_id not in holo_scores:
                continue
            deltas.append(abs(holo_scores[holo_id] - apo_scores[apo_id]))
            apo_seed_mccs.append(apo_scores[apo_id])
            holo_seed_mccs.append(holo_scores[holo_id])

        if not deltas:
            continue

        deltas = np.array(deltas)
        ged_norm = ged_data[holo_id]["ged"] / ged_data[holo_id]["nodes_holo"]

        record = {
            "apo": apo_id,
            "holo": holo_id,
            "ged_norm": ged_norm,
            "delta_mean": float(deltas.mean()),
            "delta_std": float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0,
            "n_seeds": len(deltas),
            "apo_mean_mcc": float(np.mean(apo_seed_mccs)),
            "holo_mean_mcc": float(np.mean(holo_seed_mccs)),
            "seed_deltas": [float(d) for d in deltas],
        }
        record.update(apo_extras.get(apo_id, {}))
        records.append(record)
    return records


def _build_seed_pattern(prefix, frozen_rgcn_seed, training_seed):
    """Build the testing-summary glob for a specific (frozenRGCN, training) seed
    pair, or the all-seeds wildcard when either arg is None."""
    rgcn = f"seed{frozen_rgcn_seed}" if frozen_rgcn_seed is not None else "seed*"
    tr   = f"seed{training_seed}"    if training_seed    is not None else "seed*"
    return (
        f"../train_bce_sweep/{prefix}_ranking_frozenRGCN-{rgcn}"
        f"_v2_{tr}_*_summary.json"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-rgcn-seed", type=int, default=None,
                        help="Restrict to a single frozenRGCN seed (e.g. 42, 43, 44). "
                             "When combined with --training-seed, plots a single model "
                             "with no error bars.")
    parser.add_argument("--training-seed", type=int, default=None,
                        help="Restrict to a single v2 training seed (e.g. 0, 1).")
    args = parser.parse_args()

    single_seed_mode = (
        args.frozen_rgcn_seed is not None and args.training_seed is not None
    )
    seed_tag = (
        f"_rgcnSeed{args.frozen_rgcn_seed}_trainSeed{args.training_seed}"
        if single_seed_mode else ""
    )

    set_nature_rcparams()

    apo_holo_pdbs = [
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

    #BELOW IS THE BINDING SITE GED DATA
    # ged_data = {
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

    # ged_data = {
    #     "5swe": {"ged": 4.0,  "edges_holo": 10, "edges_apo": 10, "nodes_holo": 7,  "nodes_apo": 7},
    #     "6vui": {"ged": 4.0, "edges_holo": 24, "edges_apo": 24, "nodes_holo": 10, "nodes_apo": 10},
    #     "3d0u": {"ged": 2.0,  "edges_holo": 12, "edges_apo": 10, "nodes_holo": 8,  "nodes_apo": 8},
    #     "2gdi": {"ged": 0.0,  "edges_holo": 16, "edges_apo": 16, "nodes_holo": 12, "nodes_apo": 12},
    #     "3iqn": {"ged": 30.0, "edges_holo": 24, "edges_apo": 24, "nodes_holo": 14, "nodes_apo": 14},
    #     "2z74": {"ged": 0.0,  "edges_holo": 4,  "edges_apo": 4,  "nodes_holo": 5,  "nodes_apo": 5},
    #     "6xjq": {"ged": 0.0,  "edges_holo": 14, "edges_apo": 14, "nodes_holo": 7,  "nodes_apo": 7},
    #     "6ck5": {"ged": 10.0, "edges_holo": 16, "edges_apo": 14, "nodes_holo": 12, "nodes_apo": 12},
    #     "5kx9": {"ged": 0.0,  "edges_holo": 8,  "edges_apo": 8,  "nodes_holo": 9,  "nodes_apo": 9},
    # }

    #BELOW IS THE 1 HOP BINDING SITE GED DATA
    ged_data = {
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

    # Load step-3 MCCs for the APO and HOLO test sets — either all seeds
    # (default, error bars from across-seed std) or a single (frozenRGCN, train)
    # seed pair when both flags are set (single model, no error bars).
    apo_per_seed = _load_per_seed_step3(
        _build_seed_pattern("TESTING_APO", args.frozen_rgcn_seed, args.training_seed)
    )
    holo_per_seed = _load_per_seed_step3(
        _build_seed_pattern("TESTING_HOLO", args.frozen_rgcn_seed, args.training_seed)
    )

    if single_seed_mode and (len(apo_per_seed) != 1 or len(holo_per_seed) != 1):
        raise SystemExit(
            f"Single-seed mode expected exactly one matching APO and HOLO file, "
            f"got {len(apo_per_seed)} / {len(holo_per_seed)}."
        )

    # Per-apo extras: max sequence identity to training, and apo→holo RMSD
    apo_extras_df = pd.read_csv(
        "data_csvs/apo-all-gerna-final_max_identities_rmsd.csv"
    )
    apo_extras_df["apo_pdb"] = apo_extras_df["test_id"].str[:4]
    apo_extras = {
        row.apo_pdb: {"max_identity": row.max_identity, "rmsd": row.rmsd}
        for row in apo_extras_df.itertuples(index=False)
    }

    delta_records = compute_delta_records(
        apo_holo_pdbs, ged_data, apo_per_seed, holo_per_seed,
        apo_extras=apo_extras,
    )
    print(f"Computed delta records for {len(delta_records)} apo/holo pairs")

    # Persist for downstream / reproducibility (drop seed_deltas list — kept in memory)
    out_csv = f"data_csvs/apo_holo_abs-delta_vs_ged{seed_tag}.csv"
    csv_rows = [{k: v for k, v in r.items() if k != "seed_deltas"} for r in delta_records]
    pd.DataFrame(csv_rows).to_csv(out_csv, index=False)
    print(f"Saved delta records to {out_csv}")

    os.makedirs("../figures", exist_ok=True)

    # One plain + one color-by-Holo-MCC figure per x metric
    for x_key, x_label, slug in [
        ("ged_norm",     "Normalized GED (binding site)",     "GED"),
        ("max_identity", "Max sequence identity to training", "max_identity"),
        ("rmsd",         "Apo-to-Holo RMSD (Å)",              "rmsd"),
    ]:

        plot_holo_apo_delta_panel(
            delta_records,
            x_key=x_key,
            x_label=x_label,
            metric_name="MCC",
            color_by="holo_mcc",
            show_trend_line=True,
            output_file=(
                f"../figures/Holo_minus_Apo_MCC_vs_{slug}"
                f"_coloredByHoloMCC{seed_tag}.pdf"
            ),
        )
        plt.close("all")
