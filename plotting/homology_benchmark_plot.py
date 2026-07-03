import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os

# --- Global Color Palette ---
# Okabe-Ito: Strict consistency across all manuscript figures
# GLOBAL_COLORS = {
#     "LENS-1": "#0072B2",     # Blue
#     "LENS-3": "#0072B2",     # Blue
#     "LENS-5": "#0072B2",     # Blue
#     "LENS-G": "#0072B2",     # Blue
#     "LENS": "#56B4E9",       # Light Blue
#     "GerNA-Bind": "#D55E00", # Vermilion
#     "RGCN": "#009E73",       # Green
#     "RNAsite": "#F0E442",    # Yellow
#     "AlphaFold3": "#E69F00", # Orange
#     "Chai-1": "#CC79A7"      # Reddish Purple
# }
GLOBAL_COLORS = {
    "LENS-3": "#0072B2",
    "GerNA-Bind": "#E69F00",
}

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
        "ps.fonttype": 42
    })

def plot_mcc_vs_homology_panel(model1_scores, model2_scores, sorted_pdbs,
                               identity_csv_path,
                               model1_stds=None,
                               model1_regression_points=None,
                               model1_name="Ribo-LENS-3",
                               model2_name="GerNA-Bind",
                               show_trend_lines=False,
                               output_file=None, ax=None):
    """
    Scatter plot of MCC vs. max sequence identity to the training set.
    Designed for integration into multi-panel Nature figures.

    model1_stds: optional dict[pdbid -> std MCC] to draw vertical error bars on model1 points.
    model1_regression_points: optional list of (homology, mcc) pairs used INSTEAD of the
        per-PDB means when fitting the model1 regression line (e.g. per-seed observations).
    """
    if identity_csv_path is None:
        raise ValueError("identity_csv_path is required for the scatter plot.")

    # --- Load homology data ---
    df_identity = pd.read_csv(identity_csv_path)
    identity_map = dict(zip(df_identity['test_id'], df_identity['max_identity']))
    identity_map = {k[:4]: v for k, v in identity_map.items()}

    # --- Build arrays ---
    homology, mcc1, mcc2, std1 = [], [], [], []
    for pdbid in sorted_pdbs:
        if pdbid in identity_map and pdbid in model1_scores and pdbid in model2_scores:
            homology.append(identity_map[pdbid])
            mcc1.append(model1_scores[pdbid])
            mcc2.append(model2_scores[pdbid])
            if model1_stds is not None:
                std1.append(model1_stds.get(pdbid, np.nan))

    homology = np.array(homology)
    mcc1 = np.array(mcc1)
    mcc2 = np.array(mcc2)
    std1 = np.array(std1) if model1_stds is not None else None

    # --- Calculate Stats Early for Labels ---
    stats_dict = {}
    if show_trend_lines:
        print(f"\n{'='*40}\nTrend Line Statistics (For Manuscript Caption)\n{'='*40}")

        # Model 1: use per-seed regression points if provided, else fall back to means
        if model1_regression_points is not None and len(model1_regression_points) > 0:
            reg_pts = np.array(model1_regression_points)
            m1_x, m1_y = reg_pts[:, 0], reg_pts[:, 1]
            print(f"  ({model1_name} regression uses {len(m1_x)} per-seed observations)")
        else:
            m1_x, m1_y = homology, mcc1

        for x_vals, y_vals, name in [(m1_x, m1_y, model1_name), (homology, mcc2, model2_name)]:
            slope, intercept, r_value, p_value, std_err = stats.linregress(x_vals, y_vals)
            stats_dict[name] = {'slope': slope, 'intercept': intercept, 'r_value': r_value, 'p_value': p_value}

            # Print comprehensive stats to stdout
            print(f"{name}:")
            print(f"  Slope:   {slope:.4f}")
            print(f"  R^2:     {r_value**2:.4f}")
            print(f"  p-value: {p_value:.4e}\n")

        beta_char = "\u03B2"
        label1 = f"{model1_name} ({beta_char}: {stats_dict[model1_name]['slope']:.2f})"
        label2 = f"{model2_name} ({beta_char}: {stats_dict[model2_name]['slope']:.2f})"
    else:
        label1, label2 = model1_name, model2_name

    # --- Handle Standalone vs Panel Plotting ---
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6)) # Slightly narrower default since legend is internal
    else:
        fig = ax.figure

    # --- Scatter points ---
    ax.scatter(homology, mcc1, label=label1, marker='o', s=60,
               color=GLOBAL_COLORS[model1_name], edgecolors='black', linewidth=1.2, zorder=3)
    ax.scatter(homology, mcc2, label=label2, marker='s', s=60,
               color=GLOBAL_COLORS[model2_name], edgecolors='black', linewidth=1.2, zorder=3)

    # --- Error bars for model 1 (where std is available and > 0) ---
    if std1 is not None:
        valid = np.isfinite(std1) & (std1 > 0)
        if valid.any():
            ax.errorbar(
                homology[valid], mcc1[valid], yerr=std1[valid],
                fmt='none', ecolor='black', capsize=3, linewidth=1.2, zorder=2,
            )

    # --- Trend Lines ---
    if show_trend_lines:
        x_line = np.linspace(homology.min() - 0.02, homology.max() + 0.02, 100)
        for name in [model1_name, model2_name]:
            st = stats_dict[name]
            y_line = st['slope'] * x_line + st['intercept']
            # label=None ensures these lines don't create duplicate legend entries
            ax.plot(x_line, y_line, color=GLOBAL_COLORS[name], linewidth=1.8, linestyle='--', alpha=0.8, zorder=2, label=None)

    # --- Gradient colorbar on the x-axis spine ---
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    
    gradient_height = (ylim[1] - ylim[0]) * 0.02
    ax.imshow(gradient, aspect='auto', cmap='viridis',
              extent=[xlim[0], xlim[1], ylim[0] - gradient_height, ylim[0]],
              zorder=1, clip_on=False, alpha=0.6)
    
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    # --- Axis labels and styling ---
    ax.set_xlabel('Max Sequence Identity to Training Set')
    ax.set_ylabel('MCC Score')
    ax.set_title("") 
    ax.axhline(y=0, color='grey', linewidth=1.2, linestyle='-', alpha=0.5, zorder=1)
    
    # Legend internal placement ("best" automatically finds the quadrant with the least data)
    ax.legend(loc="best", frameon=True)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches='tight', transparent=True)
        print(f"Saved figure to {output_file}")

    return ax


# ===========================================================================
# Config-driven model selection (compatible with train_bce_sweep file names)
#   ranking_{frozen|train}RGCN-seed{rgcn}_v2_seed{pool}
#       _Do{dropout:.2e}_posT{thr:.2e}[_selBCE]_summary.json
#   ('_selBCE' present iff the run was selected by validation BCE, not AUPRC.)
# Lets you pull the "our model" per-PDB MCC for a specified run configuration,
# either averaged across the 6 seeds, for the single best seed, or for one seed.
# ===========================================================================

def config_glob(sweep_dir, backbone, dropout, pos_threshold, sel,
                rgcn_seed="*", pool_seed="*"):
    """Build the GERNA-test summary-json glob for one run configuration.

    Uses the literal `ranking_` prefix so the re-evaluation files
    (`TESTING_APO_*`, `TESTING_HOLO_*`) in the same folder are never matched.
    `rgcn_seed`/`pool_seed` may be "*" to span all seeds.
    """
    train_str = "train" if str(backbone).lower() in ("train", "true", "1") else "frozen"
    sel_tag = "" if str(sel).lower() == "auprc" else "_selBCE"
    do, thr,= f"{dropout:.2e}", f"{pos_threshold:.2e}"
    rs = "*" if rgcn_seed in (None, "*") else f"{int(rgcn_seed)}"
    ps = "*" if pool_seed in (None, "*") else f"{int(pool_seed)}"
    fname = (f"ranking_{train_str}RGCN-seed{rs}_v2_seed{ps}"
             f"_Do{do}_posT{thr}{sel_tag}_summary.json")
    return os.path.join(sweep_dir, fname)


def per_pdb_metric(path, split="test", step=3, metric="mcc"):
    """{pdb4 -> metric} from {split}_greedy_sweep.per_structure[step] in one run."""
    with open(path) as f:
        d = json.load(f)
    ps = (d.get(f"{split}_greedy_sweep", {}) or {}).get("per_structure", {}).get(str(step), {})
    return {k[:4]: v[metric] for k, v in ps.items() if metric in v}


def per_pdb_all_metrics(path, split="test", step=3):
    """{pdb4 -> full per-structure metric dict} from one run.

    Like per_pdb_metric but keeps the whole sub-dict (mcc, precision, recall,
    f1, auprc, n_nodes, n_true_positive, n_pred_positive) with a single read,
    so the per-RNA CSV can carry every field both models share.
    """
    with open(path) as f:
        d = json.load(f)
    ps = (d.get(f"{split}_greedy_sweep", {}) or {}).get("per_structure", {}).get(str(step), {})
    return {k[:4]: dict(v) for k, v in ps.items()}


def agg_step_metric(path, split="val", step=3, metric="mcc"):
    """Aggregate (all-structure) {split}_greedy_sweep[step][metric] for one run."""
    with open(path) as f:
        d = json.load(f)
    return (d.get(f"{split}_greedy_sweep", {}) or {}).get(str(step), {}).get(metric, float("nan"))


def collect_model1(sweep_dir, backbone, dropout, pos_threshold, sel,
                   step=3, metric="mcc", plot_split="test", mode="mean",
                   rgcn_seed=None, pool_seed=None,
                   best_split="val", best_step=None, best_metric=None):
    """Gather the "our model" per-PDB data for a run configuration.

    mode:
      'mean' -> per-PDB mean (+ std) across all matching seeds; per-seed obs kept
                for the regression line.
      'best' -> the single seed with the highest aggregate `best_split` step
                metric (validation by default, so no test-set selection bias).
      'seed' -> one explicit (rgcn_seed, pool_seed).

    Returns dict: scores{pdb->mcc}, stds{pdb->std}|None, per_seed[list of {pdb->mcc}],
    paths, label.
    """
    best_step = step if best_step is None else best_step
    best_metric = metric if best_metric is None else best_metric

    if mode == "seed":
        if rgcn_seed is None or pool_seed is None:
            raise ValueError("mode='seed' requires rgcn_seed and pool_seed")
        pattern = config_glob(sweep_dir, backbone, dropout, pos_threshold, sel,
                              rgcn_seed, pool_seed)
    else:
        pattern = config_glob(sweep_dir, backbone, dropout, pos_threshold, sel)
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No summary files match:\n  {pattern}")

    if mode == "mean":
        per_seed = [per_pdb_metric(p, plot_split, step, metric) for p in paths]
        pdbs = sorted(set().union(*[d.keys() for d in per_seed]))
        scores, stds = {}, {}
        for pdb in pdbs:
            vals = [d[pdb] for d in per_seed if pdb in d]
            scores[pdb] = float(np.mean(vals))
            stds[pdb] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return {"scores": scores, "stds": stds, "per_seed": per_seed,
                "paths": paths, "label": f"mean of {len(paths)} seeds"}

    if mode == "best":
        ranked = sorted(
            paths, key=lambda p: (agg_step_metric(p, best_split, best_step, best_metric)
                                  if np.isfinite(agg_step_metric(p, best_split, best_step, best_metric))
                                  else -np.inf),
            reverse=True)
        print(f"  Best-seed ranking by {best_split} step{best_step} {best_metric}:")
        for p in ranked:
            print(f"    {agg_step_metric(p, best_split, best_step, best_metric):+.4f}  "
                  f"{os.path.basename(p)}")
        best_path = ranked[0]
        bv = agg_step_metric(best_path, best_split, best_step, best_metric)
        scores = per_pdb_metric(best_path, plot_split, step, metric)
        return {"scores": scores, "stds": None, "per_seed": [scores],
                "paths": [best_path],
                "label": f"best seed ({best_split} step{best_step} {best_metric}={bv:.3f})"}

    # mode == 'seed'
    scores = per_pdb_metric(paths[0], plot_split, step, metric)
    return {"scores": scores, "stds": None, "per_seed": [scores],
            "paths": [paths[0]], "label": f"seed rgcn{rgcn_seed}/pool{pool_seed}"}


def regression_points_from_per_seed(per_seed, identity_map):
    """Flatten [{pdb->mcc}, ...] into [(homology, mcc), ...] for the trend line."""
    pts = []
    for d in per_seed:
        for pdb, mcc in d.items():
            if pdb in identity_map:
                pts.append((identity_map[pdb], mcc))
    return pts


def main():
    import argparse

    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(here)
    data_dir = os.path.join(here, "data_csvs")

    ap = argparse.ArgumentParser(
        description="Plot MCC-vs-homology for a specified run configuration from "
                    "train_bce_sweep (mean across seeds, the best seed, or one seed).")
    # --- which run configuration (matches train_bce_sweep file names) ---
    ap.add_argument("--sweep-dir", default=os.path.join(repo_root, "train_bce_sweep"))
    ap.add_argument("--backbone", choices=["frozen", "train"], default="frozen")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--sel", choices=["auprc", "bce"], default="auprc",
                    help="model-selection criterion of the run to plot")
    ap.add_argument("--step", type=int, default=3, choices=[3, 5],
                    help="pooling step whose per-structure MCC to plot")
    # --- which seed(s) ---
    ap.add_argument("--mode", choices=["mean", "best", "seed"], default="mean")
    ap.add_argument("--rgcn-seed", type=int, default=None, help="for --mode seed")
    ap.add_argument("--pool-seed", type=int, default=None, help="for --mode seed")
    ap.add_argument("--best-split", choices=["val", "test"], default="val",
                    help="how to pick the best seed (--mode best); 'val' avoids "
                         "test-set selection bias")
    # --- output / cosmetics ---
    ap.add_argument("--model1-name", default=None, help="defaults to LENS-<step>")
    ap.add_argument("--output", default=None)
    ap.add_argument("--no-trend", action="store_true", help="hide regression lines")
    args = ap.parse_args()

    set_nature_rcparams()

    # --- homology ordering + GerNA-Bind baseline (fixed reference data) ---
    hom_csv = os.path.join(data_dir, "gerna_seq_homology_max_identities.csv")
    df = pd.read_csv(hom_csv).sort_values("max_identity")
    sorted_pdbs = [x[:4] for x in df["test_id"].tolist()]
    identity_map = {k[:4]: v for k, v in zip(df["test_id"], df["max_identity"])}

    with open(os.path.join(data_dir, "Gernabind_per_pdb_performance.json")) as fp:
        gerna_mod = json.load(fp)
    gerna_MCCs = {k: gerna_mod[k]["metrics"]["MCC"] for k in gerna_mod}

    # --- "our model" data for the specified configuration ---
    print(f"Config: {args.backbone} RGCN | Do={args.dropout} | posT={args.threshold} | "
          f"sel={args.sel} | step={args.step} | "
          f"mode={args.mode}")
    m1 = collect_model1(
        args.sweep_dir, args.backbone, args.dropout, args.threshold,
        args.sel, step=args.step, metric="mcc", plot_split="test",
        mode=args.mode, rgcn_seed=args.rgcn_seed, pool_seed=args.pool_seed,
        best_split=args.best_split,
    )
    print(f"  -> {m1['label']} ({len(m1['scores'])} structures)")

    regression_pts = regression_points_from_per_seed(m1["per_seed"], identity_map)

    model1_name = args.model1_name or f"Ribo-LENS-{args.step}"
    GLOBAL_COLORS.setdefault(model1_name, "#0072B2")  # fallback to LENS blue

    if args.output:
        out = args.output
    else:
        seed_tag = (f"_rgcn{args.rgcn_seed}-pool{args.pool_seed}"
                    if args.mode == "seed" else f"_{args.mode}")
        out = os.path.join(
            here, "figures",
            f"homology_{args.backbone}_sel{args.sel}_Do{args.dropout}"
            f"_step{args.step}{seed_tag}.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # --- Per-RNA performance table (CSV) ---
    # Carry every metric both models share (mcc, precision, recall, f1, auprc)
    # plus the structure descriptors (n_nodes, n_true_positive) so downstream
    # analysis can decompose where the MCC gaps come from. LENS metrics are
    # averaged across exactly the seed files the plot used (m1["paths"]);
    # GerNA metrics come straight from its per-PDB performance JSON.
    shared_metrics = ["mcc", "precision", "recall", "f1", "auprc"]
    gerna_key = {"mcc": "MCC", "precision": "Precision", "recall": "Recall",
                 "f1": "F1", "auprc": "AUPRC"}

    # LENS: {pdb -> {metric -> mean across seeds}} and structure descriptors.
    per_seed_full = [per_pdb_all_metrics(p, "test", args.step) for p in m1["paths"]]
    lens_metrics, descriptors = {}, {}
    all_pdbs = sorted(set().union(*[d.keys() for d in per_seed_full])) if per_seed_full else []
    for pdb in all_pdbs:
        present = [d[pdb] for d in per_seed_full if pdb in d]
        lens_metrics[pdb] = {
            m: float(np.mean([v[m] for v in present if m in v]))
            for m in shared_metrics if any(m in v for v in present)
        }
        # n_nodes / n_true_positive are structure constants; take from first seed
        descriptors[pdb] = {k: present[0].get(k) for k in ("n_nodes", "n_true_positive")}

    rows = []
    for pdbid in sorted_pdbs:
        if pdbid in m1["scores"] and pdbid in gerna_MCCs:
            gmet = gerna_mod.get(pdbid, {}).get("metrics", {})
            row = {
                "pdb_id": pdbid,
                "max_identity": identity_map.get(pdbid, np.nan),
                "n_nodes": descriptors.get(pdbid, {}).get("n_nodes", np.nan),
                "n_true_positive": descriptors.get(pdbid, {}).get("n_true_positive", np.nan),
                f"{model1_name}_mcc": m1["scores"][pdbid],
                f"{model1_name}_mcc_std": (m1["stds"].get(pdbid, np.nan)
                                           if m1["stds"] is not None else np.nan),
            }
            for m in shared_metrics:
                if m == "mcc":
                    continue  # already added above (with its std)
                row[f"{model1_name}_{m}"] = lens_metrics.get(pdbid, {}).get(m, np.nan)
            row["GerNA-Bind_mcc"] = gerna_MCCs[pdbid]
            for m in shared_metrics:
                if m == "mcc":
                    continue
                row[f"GerNA-Bind_{m}"] = gmet.get(gerna_key[m], np.nan)
            rows.append(row)
    csv_out = os.path.splitext(out)[0] + "_per_rna.csv"
    pd.DataFrame(rows).to_csv(csv_out, index=False)
    print(f"Saved per-RNA performance table to {csv_out}")

    plot_mcc_vs_homology_panel(
        model1_scores=m1["scores"],
        model2_scores=gerna_MCCs,
        sorted_pdbs=sorted_pdbs,
        identity_csv_path=hom_csv,
        model1_stds=m1["stds"],                       # None for single-seed modes
        model1_regression_points=regression_pts,
        model1_name=model1_name,
        model2_name="GerNA-Bind",
        show_trend_lines=not args.no_trend,
        output_file=out,
    )


if __name__ == "__main__":
    main()