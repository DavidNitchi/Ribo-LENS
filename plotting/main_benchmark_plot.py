import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import numpy as np
from matplotlib import cm
from scipy import stats
from adjustText import adjust_text

# Set tool name
tool_name = "Ribo-LENS"

# 1. Color Palette: Okabe-Ito (Colorblind safe, strictly avoids red-green conflicts)
okabe_ito = [
    "#0072B2", # Blue
    "#E69F00", # Orange
   # "#D55E00", # Vermilion
    "#009E73", # Green (safe with magenta/orange)
    "#CC79A7", # Reddish Purple / Magenta
    "#56B4E9", # Light Blue
    "#F0E442", # Yellow
    "#999999"  # Grey
]

def set_nature_rcparams():
    """Sets matplotlib defaults to align with Nature formatting guidelines."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], # Nature prefers Arial/Helvetica
        "font.size": 10,               # Larger, consistent base font
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 1.2,         # Thicker axes lines
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "patch.linewidth": 1.2,        # Thicker borders on bars
        "pdf.fonttype": 42,            # Ensures fonts are embedded in the PDF
        "ps.fonttype": 42
    })

def plot_benchmark_panel(df, model_colors, std_df=None, out_path=None, ax=None):
    """
    Plot benchmark results as a grouped bar chart.
    Accepts an 'ax' argument for seamless integration into multi-panel figures.
    If std_df is provided, error bars are drawn for models with available std values.
    """
    # Set metrics as index and melt
    df = df.set_index("Metric")
    df_melted = df.reset_index().melt(id_vars="Metric", var_name="Model", value_name="Score")

    # Handle standalone vs multi-panel plotting
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    # Create barplot
    sns.barplot(
        data=df_melted,
        x="Metric",
        y="Score",
        hue="Model",
        palette=model_colors,
        ax=ax,
        edgecolor="black", # Adds crisp definition to the bars per supervisor feedback
        linewidth=1.2
    )

    # Overlay error bars where std data is available
    if std_df is not None:
        std_indexed = std_df.set_index("Metric")
        metrics = list(df.index)
        models = list(df.columns)
        for container, model in zip(ax.containers, models):
            if model not in std_indexed.columns:
                continue
            for bar, metric in zip(container, metrics):
                std_val = std_indexed.loc[metric, model]
                if pd.notna(std_val) and std_val > 0:
                    x = bar.get_x() + bar.get_width() / 2
                    ax.errorbar(
                        x, bar.get_height(), yerr=std_val,
                        fmt="none", ecolor="black", capsize=3, linewidth=1.2
                    )

    ax.set_ylabel("Score")
    ax.set_xlabel("") # Remove x-label as metric names are self-explanatory

    # Remove title per journal guidelines (belongs in caption)
    ax.set_title("")

    # Clean up legend, remove the legend title to save space, remove frame
    ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="best", frameon=True)

    # Despine top and right axes for a modern, clean scientific look
    sns.despine(ax=ax)

    if out_path:
        # bbox_inches="tight" ensures the external legend isn't clipped
        # dpi=300 meets Nature's high-res requirements
        fig.savefig(out_path, dpi=300, bbox_inches="tight", transparent=True)
        print(f"Saved figure to {out_path}")

    return ax

# --- Data Setup ---
metrics = ["MCC", "Precision", "Recall", "F1", "AUPRC"]
metric_cols = ["mcc", "precision", "recall", "f1", "auprc"]

# Pull LENS-1 and LENS-3 from the GERNA step sweep (mean and std per metric)
step_sweep = pd.read_csv("data_csvs/GERNA_step_sweep_metrics.csv").set_index("step")
lens1_mean = [step_sweep.loc[1, f"{m}_mean"] for m in metric_cols]
lens1_std  = [step_sweep.loc[1, f"{m}_std"]  for m in metric_cols]
lens3_mean = [step_sweep.loc[3, f"{m}_mean"] for m in metric_cols]
lens3_std  = [step_sweep.loc[3, f"{m}_std"]  for m in metric_cols]

# Pull RGCN global metrics (mean and std) from the RGCN sweep results
rgcn_sweep = pd.read_csv("data_csvs/GERNA_rgcn_sweep_results.csv").set_index("metric")
rgcn_mean = [rgcn_sweep.loc[f"global_{m}", "mean"] for m in metric_cols]
rgcn_std  = [rgcn_sweep.loc[f"global_{m}", "std"]  for m in metric_cols]

# Static benchmark numbers (no per-metric std available)
gernabind_mean = [0.321, 0.397, 0.338, 0.365, 0.270]
rnasite_mean    = [0.022, 0.087, 0.176, 0.116, 0.104]
alphafold3_mean = [0.165, 0.189, 0.311, 0.235, 0.164]
chai1_mean      = [0.042, 0.103, 0.162, 0.126, 0.122]

gernabind_data = {
    "Metric": metrics,
    #f"{tool_name}-1": lens1_mean,
    f"{tool_name}-3": lens3_mean,
    "GerNA-Bind": gernabind_mean,
    "RGCN": rgcn_mean,
    "RNAsite": rnasite_mean,
    "AlphaFold3": alphafold3_mean,
    "Chai-1": chai1_mean,
}
gerna_df = pd.DataFrame(gernabind_data)

# Companion std table — NaN where no std is available so error bars are skipped
gernabind_std = {
    "Metric": metrics,
    #f"{tool_name}-1": lens1_std,
    f"{tool_name}-3": lens3_std,
    "GerNA-Bind": [np.nan] * len(metrics),
    "RGCN": rgcn_std,
    "RNAsite": [np.nan] * len(metrics),
    "AlphaFold3": [np.nan] * len(metrics),
    "Chai-1": [np.nan] * len(metrics),
}
gerna_std_df = pd.DataFrame(gernabind_std)

# Save a long-form CSV of mean/std for future plotting reuse
mean_long = gerna_df.melt(id_vars="Metric", var_name="Model", value_name="Mean")
std_long = gerna_std_df.melt(id_vars="Metric", var_name="Model", value_name="Std")
combined_long = mean_long.merge(std_long, on=["Metric", "Model"])
combined_csv_path = "data_csvs/main_benchmark_data.csv"
combined_long.to_csv(combined_csv_path, index=False)
print(f"Saved benchmark data to {combined_csv_path}")

# Map models to the colorblind-safe Okabe-Ito palette systematically
#models = [f"{tool_name}-1", f"{tool_name}-3", "GerNA-Bind", "RGCN", "RNAsite", "AlphaFold3", "Chai-1"]
models = [f"{tool_name}-3", "GerNA-Bind", "RGCN", "RNAsite", "AlphaFold3", "Chai-1"]

model_colours = {model: okabe_ito[i % len(okabe_ito)] for i, model in enumerate(models)}

# Apply Nature formatting settings globally
set_nature_rcparams()

# Ensure output directory exists
out_dir = "../figures/"
os.makedirs(out_dir, exist_ok=True)
fig_name = "Gernabind_Benchmark_Performance.pdf"

# Generate standalone figure
plot_benchmark_panel(
    gerna_df, model_colours, std_df=gerna_std_df,
    out_path=os.path.join(out_dir, fig_name),
)