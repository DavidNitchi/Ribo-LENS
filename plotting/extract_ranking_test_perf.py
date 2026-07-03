import json
import pandas as pd
import numpy as np
from collections import defaultdict
import os
import glob

TEST_SET = "GERNA"
SAVE_DIR = "./data_csvs/"


# ===========================================================================
# Reusable extraction / aggregation helpers
#   These are intentionally generic and side-effect free so other scripts
#   (e.g. summarize_model_sweep.py) can import them instead of duplicating the
#   metric-parsing and mean/std logic.
# ===========================================================================

def extract_greedy_sweep_records(data, prefix="test"):
    """Pull per-step and per-structure records from a `{prefix}_greedy_sweep`.

    `prefix` is "val" or "test" — the ``val_greedy_sweep`` and
    ``test_greedy_sweep`` blocks share an identical schema, so the same parser
    serves both splits.

    Returns ``(step_records, struct_records)``:
      step_records:   ``[{"step": k, mcc, precision, recall, f1, auprc, ...}]``
      struct_records: ``[{"pooling_step": k, "structure": name, mcc, ...}]``

    Steps that did not complete (stored as ``{"note": ...}``) are skipped so
    they don't pollute the numeric aggregation.
    """
    key = f"{prefix}_greedy_sweep"
    step_records, struct_records = [], []
    sweep = data.get(key)
    if not sweep:
        return step_records, struct_records

    for step_val, metrics in sweep.items():
        if step_val == "per_structure":
            # Handle per-structure sub-dictionary: {pool_step: {struct: metrics}}
            for pool_step, structures in metrics.items():
                for struct_name, struct_metrics in structures.items():
                    record = {
                        "pooling_step": int(pool_step),
                        "structure": struct_name,
                    }
                    record.update(struct_metrics)
                    struct_records.append(record)
        else:
            if not isinstance(metrics, dict) or "note" in metrics:
                continue  # step k never completed for any structure
            record = {"step": int(step_val)}
            record.update(metrics)
            step_records.append(record)

    return step_records, struct_records


def summarize_sweep_records(records_list, groupby_col="step"):
    """Group records by ``groupby_col`` and return a mean/std DataFrame.

    Flattens the ``(metric, agg)`` MultiIndex into e.g. ``auprc_mean`` /
    ``auprc_std``. Returns ``None`` for empty input.
    """
    if not records_list:
        return None
    df = pd.DataFrame(records_list)
    grouped = df.groupby(groupby_col).agg(["mean", "std"])
    # Flatten the MultiIndex columns (turns ('mcc', 'mean') into 'mcc_mean')
    grouped.columns = [f"{col[0]}_{col[1]}" for col in grouped.columns]
    return grouped


def process_and_save_sweep(records_list, groupby_col, out_csv):
    """Summarize sweep records by ``groupby_col`` and write them to ``out_csv``.

    No-op when there are no records.
    """
    grouped = summarize_sweep_records(records_list, groupby_col)
    if grouped is None:
        return
    grouped.to_csv(out_csv)
    print(f"Saved: {out_csv}")


def aggregate_and_save_metrics(json_paths):
    """
    Reads JSON files and cleanly aggregates metrics into separate structured CSVs:
    - Global metrics
    - Top-K Sweep metrics (grouped by step)
    - Greedy Sweep metrics (grouped by step)
    - Per-Structure metrics (grouped by pooling step)
    """
    global_records = []
    topk_records = []
    greedy_records = []
    struct_records = []

    for path in json_paths:
        with open(path, "r") as f:
            data = json.load(f)

        # 1. Extract Global Metrics
        if "test_global" in data:
            global_records.append(data["test_global"])

        # 2. Extract Top-K Sweep Metrics
        if "test_topk_sweep" in data:
            for k_val, metrics in data["test_topk_sweep"].items():
                record = {"step": int(k_val)}
                record.update(metrics)
                topk_records.append(record)

        # 3. Extract Greedy Sweep & Per-Structure Metrics (shared helper)
        steps, structs = extract_greedy_sweep_records(data, prefix="test")
        greedy_records.extend(steps)
        struct_records.extend(structs)

    # ==========================================
    # Process & Save Everything
    # ==========================================

    # Global Metrics (Single row per run, aggregated into one mean/std table)
    if global_records:
        df_global = pd.DataFrame(global_records)
        summary_global = pd.DataFrame({
            "mean": df_global.mean(),
            "std": df_global.std()
        })
        summary_global.to_csv(f"{SAVE_DIR}{TEST_SET}_global_metrics.csv", index_label="metric")
        print("Saved: global_metrics.csv")

    # # Top-K Sweep
    # process_and_save_sweep(topk_records, "step", "sweep_topk_metrics.csv")

    # Greedy Sweep
    process_and_save_sweep(greedy_records, "step", f"{SAVE_DIR}{TEST_SET}_step_sweep_metrics.csv")

    # Per-Structure Metrics (Separate CSV for each pooling step)
    if struct_records:
        df_struct = pd.DataFrame(struct_records)
        unique_steps = df_struct["pooling_step"].unique()

        for step in unique_steps:
            # Filter for this specific pooling step and drop the step column
            df_step = df_struct[df_struct["pooling_step"] == step].drop(columns=["pooling_step"])

            # Group by structure name
            grouped = df_step.groupby("structure").agg(['mean', 'std'])
            grouped.columns = [f"{col[0]}_{col[1]}" for col in grouped.columns]

            out_csv = f"{SAVE_DIR}{TEST_SET}_per_structure_pooling_{step}.csv"
            grouped.to_csv(out_csv)
            print(f"Saved: {out_csv}")

# ==========================================
# Example Usage:
# ==========================================
if __name__ == "__main__":
    # Define your list of JSON file paths here
    results_dir = "../train_bce_sweep/"
    rgcn_seeds = [42, 43, 44]
    train_seeds = [1, 2, 3]
    json_files = [
        #os.path.join(results_dir, f"ranking_trainRGCN-seed{r_seed}_v2_seed{t_seed}_Do0.00e+00_posT5.00e-01_summary.json") for t_seed in train_seeds for r_seed in rgcn_seeds
        os.path.join(results_dir, f"ranking_frozenRGCN-seed{r_seed}_v2_seed{t_seed}_Do0.00e+00_posT5.00e-01_summary.json") for t_seed in train_seeds for r_seed in rgcn_seeds
    ]

    # Run the compiler
    df_results = aggregate_and_save_metrics(
        json_paths=json_files,
    )

    # Print the first few rows of the compiled dataframe
    if df_results is not None:
        print("\nPreview of Compiled Data:")
        print(df_results.head())
