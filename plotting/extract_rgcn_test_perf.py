import json
import pandas as pd
import glob
import os

def aggregate_and_save_metrics(json_paths, out_csv_path="aggregated_metrics.csv"):
    """
    Reads multiple JSON files containing 'test_global' and 'test_topk_sweep'
    metrics, calculates the mean and standard deviation across all files,
    and saves the summary to a CSV.
    """
    all_runs = []

    for path in json_paths:
        with open(path, "r") as f:
            data = json.load(f)
            
        flat_record = {}

        # 1. Extract Global Metrics
        if "test_global" in data:
            for metric, value in data["test_global"].items():
                flat_record[f"global_{metric}"] = value

        # 2. Extract Top-K Sweep Metrics
        if "test_topk_sweep" in data:
            for k_val, metrics in data["test_topk_sweep"].items():
                for metric, value in metrics.items():
                    flat_record[f"topk_{k_val}_{metric}"] = value

        all_runs.append(flat_record)

    # Convert the list of flat dictionaries into a pandas DataFrame
    # Rows = individual runs, Columns = metrics
    df = pd.DataFrame(all_runs)

    # Calculate mean and standard deviation across all runs
    summary_df = pd.DataFrame({
        "mean": df.mean(),
        "std": df.std()
    })

    # Save to CSV where the rows are the metric names
    summary_df.to_csv(out_csv_path, index_label="metric")
    print(f"Successfully aggregated {len(json_paths)} files into {out_csv_path}")
    
    return summary_df

# ==========================================
# Example Usage
# ==========================================
if __name__ == "__main__":
    # Example: Grab all json files in a specific directory
    # json_files = glob.glob("results/seed_*.json")
    results_dir = "../train_bce_sweep/"
    seeds = [42, 43, 44]
    json_files = [os.path.join(results_dir, f"rgcn_baseline_ablation_seed{seed}_rgcn_ablation.json") for seed in seeds]
    
    aggregate_and_save_metrics(json_files, "final_sweep_results.csv")