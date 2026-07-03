# Ribo-LENS

Ribo-LENS predicts **RNA small-molecule binding-site residues** from RNA
structure. It couples a relational graph convolutional network (RGCN) backbone
that scores individual residues with an **edge-pooling ranking head** that
greedily coarsens the RNA graph toward compact, contiguous binding sites. This
repository contains the code, datasets, and trained model checkpoints used in
the paper.

> **Note:** This README documents the released artifact. The Zenodo archive with
> the data and checkpoints is referenced as `<ZENODO_URL>` / DOI `<ZENODO_DOI>` —
> replace these placeholders once the record is published.

## Repository structure

```
Ribo-LENS/
├── src/
│   ├── train_ranking.py           # model architectures + core training/eval routines (library)
│   ├── run_ranking_training.py    # train the edge-pooling ranking head (driver + config)
│   ├── run_ranking_testing.py     # evaluate trained ranking checkpoints on a test set
│   ├── predict_binding_residues.py# CLI: output predicted binding residues per structure
│   ├── rgcn_base_benchmark.py     # train/benchmark the base RGCN backbone
│   └── data_utils.py              # dataloader + checkpoint path resolution helpers
├── plotting/                      # analysis + figure-generation scripts (see below)
├── data/                          # NOT in git — download from Zenodo (see "Data & checkpoints")
│   ├── dataloaders/               # small saved torch DataLoaders (*.pt)
│   ├── datasets/                  # rnaglib graph data the loaders read (*.json)
│   └── model_ckpts/               # trained checkpoints (base RGCN + ranking heads)
├── requirements.txt
└── README.md
```

The three model architectures live in [`src/train_ranking.py`](src/train_ranking.py):
`simpleRGCN` and `LinearProjRGCN` (the RGCN backbones; the paper uses
`LinearProjRGCN`) and `PoolingModel` (the edge-pooling ranking head).

## Installation

The code was developed and run with the `bindingSiteEnv` conda environment.

```bash
conda create -n bindingSiteEnv python=3.10
conda activate bindingSiteEnv
pip install -r requirements.txt
```

`requirements.txt` pins the direct dependencies used in the paper; transitive
dependencies resolve automatically. Two notes:

- **`torch` / `torch-geometric`** must match your platform (CPU or a specific
  CUDA version). If `pip install` picks the wrong build, follow the
  platform-specific instructions at <https://pytorch.org> and
  <https://pytorch-geometric.readthedocs.io>.
- **`rnaglib`** is required even though no script imports it directly — the saved
  DataLoaders under `data/dataloaders/` are pickled `rnaglib` objects and cannot
  be loaded without it.

## Data & checkpoints

The `data/` folder is distributed as a single `data.zip` on Zenodo (it is too
large / not appropriate for git). Download it and unzip **at the repository
root**:

```bash
# from the Ribo-LENS/ directory
curl -L -o data.zip <ZENODO_URL>      # or download data.zip manually
unzip data.zip                        # creates data/{dataloaders,datasets,model_ckpts}
```

After unzipping you should have:

- `data/dataloaders/*.pt` — the saved DataLoaders (thin wrappers that read graphs
  lazily from `data/datasets/`).
- `data/datasets/<name>/dataset/*.json` — the rnaglib graph data.
- `data/model_ckpts/*.pt` — 3 base RGCN backbones (seeds 42/43/44) and 9 ranking
  heads (3 backbone seeds × 3 pooling-head seeds).

### Datasets

| Loader (`data/dataloaders/`) | Contents |
| --- | --- |
| `gerna_train.pt` / `gerna_val.pt` | GerNA training / validation split (ChimeraX 4 Å binding sites) |
| `gerna_test.pt` | GerNA-Bind held-out test set |
| `holo_test.pt` | Holo (ligand-bound) annotated structures |
| `apo_test.pt` | Apo structures for the same chains as `holo_test` |
| `robin_rhofold_rnas.pt` | ROBIN RNAs, RhoFold-predicted structures |
| `6XRZ_strucutre.pt`, `9EOW_structure.pt` | Individual case-study structures |

Node features are 644-dimensional; the pooling head consumes a 257-d input
(256-d backbone embedding + 1 residue logit).

## Running the code

**Run all scripts from the repository root** (e.g. `python src/...`). The
dataloader and checkpoint paths are resolved relative to the repo, and generated
outputs are written to repo-root subfolders.

### 1. Predict binding residues (quick start)

Output the predicted binding-site residues for every structure in a dataset:

```bash
python src/predict_binding_residues.py \
    --checkpoint data/model_ckpts/ranking_frozenRGCN-seed42_v2_seed1_Do0.00e+00_posT5.00e-01_best.pt \
    --data gerna_test.pt \
    --num-steps 3 --threshold 0.5 \
    --output predicted_binding_residues.json
```

`--data` accepts a bare loader name from `data/dataloaders/` (e.g. `gerna_test.pt`)
or a path to any saved loader. The output JSON maps each structure to its
predicted binding residues (in `PDB.Chain.ResID` format), grouped binding sites,
and — when the dataset carries labels — the true binding residues for comparison:

```json
"8i45_A": {
  "predicted_binding_residues": ["8i45.A.15", "8i45.A.14", "8i45.A.5", "8i45.A.4"],
  "true_binding_residues":      ["8i45.A.14", "8i45.A.16", "8i45.A.4", "8i45.A.5"],
  "num_sites": 1
}
```

### 2. Evaluate on a test set

`run_ranking_testing.py` loads the trained ranking checkpoints and reports
edge-level AUPRC plus a per-structure greedy-pooling sweep (MCC, precision,
recall, F1, AUPRC), writing a `TESTING_*_summary.json` per run:

```bash
python src/run_ranking_testing.py
```

It sweeps the 3 × 3 (backbone seed × pooling-head seed) checkpoints and the test
set defined in `make_config` (`gerna_test.pt` by default; edit the `data['test']`
entry or the seed loops in the script to change what is evaluated).

### 3. Train from scratch

Training is two stages. First train the base RGCN backbone:

```bash
python src/rgcn_base_benchmark.py
```

which writes a backbone checkpoint (best validation MCC) to its `save_dir`. Then
train the edge-pooling ranking head on top of it:

```bash
python src/run_ranking_training.py
```

`run_ranking_training.py` sweeps seeds via `make_config` and, for each run,
writes `{run_name}_log.jsonl`, `{run_name}_summary.json`, and
`{run_name}_best.pt` to its `save_dir` (`sweep_bce_ranking/` by default). The
backbone checkpoint it loads is set in `make_config` under `rgcn['checkpoint']`.

## Reproducing the paper figures

The `plotting/` scripts aggregate the per-run `*_summary.json` files into CSVs
and render the manuscript figures. Typical flow:

1. Aggregate test metrics: `extract_ranking_test_perf.py` (ranking head) and
   `extract_rgcn_test_perf.py` (base RGCN) write summary CSVs into
   `plotting/data_csvs/`.
2. Render figures: e.g. `main_benchmark_plot.py` (main benchmark bar chart),
   `step_sweep_vs_gernabind_plot.py`, `apo_holo_step_sweep_plot.py`,
   `homology_benchmark_plot.py`, and `homology_benchmark_analysis.py` (per-RNA
   statistics). Most take `--help` for options.

Notes:

- The scripts read training/eval summaries from a sweep directory (`--sweep-dir`,
  default `train_bce_sweep/`). Point this at the directory your runs wrote to
  (`sweep_bce_ranking/` by default), or pass `--sweep-dir` explicitly.
- Figures are written either to `plotting/figures/` (argparse-based scripts) or
  to a repo-root `figures/` folder, depending on the script.
- Some CSVs under `plotting/data_csvs/` are committed reference inputs (sequence
  identities, apo→holo RMSDs, the GerNA-Bind per-PDB scores); others are
  regenerated by the extract scripts.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).

## Citation

If you use Ribo-LENS, please cite:

```bibtex
<CITATION_BIBTEX>
```
