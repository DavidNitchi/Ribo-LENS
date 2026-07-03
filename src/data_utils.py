"""
Helpers for locating the datasets and loading the saved DataLoaders.

Repository layout
-----------------
    <repo>/
      data/
        dataloaders/   *.pt  (small saved torch DataLoaders, tracked in the repo)
        datasets/      <name>/dataset/*.json  (the rnaglib graph data; from Zenodo)
      src/             this file and the scripts

The ``.pt`` files under ``data/dataloaders`` are thin wrappers: each holds an
rnaglib ``RNADataset`` that reads its per-structure ``.json`` graphs lazily from
``data/datasets/<name>/dataset`` at iteration time. The dataset path stored
inside a loader is *repo-relative* (``data/datasets/<name>/dataset``), so it
resolves when a script is run from the repository root.

``load_dataloader`` additionally re-anchors that path to an absolute location
derived from this file's position (``REPO_ROOT``), so scripts work regardless of
the current working directory (e.g. run from ``src/``) and on any machine after
the datasets are downloaded -- no paths need editing by hand.
"""

from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATALOADER_DIR = DATA_DIR / "dataloaders"
DATASET_DIR = DATA_DIR / "datasets"
CKPT_DIR = DATA_DIR / "model_ckpts"


def resolve_checkpoint(path):
    """Resolve a model checkpoint path to something that exists on disk.

    Tries, in order: the path as given, then its basename under
    ``data/model_ckpts``. The fallback lets the published checkpoints be found
    by name even when a path baked into an older checkpoint's config points at
    the directory it was originally trained in. Raises ``FileNotFoundError`` if
    neither resolves. Returns a string path.
    """
    p = Path(path)
    if p.exists():
        return str(p)
    candidate = CKPT_DIR / p.name
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError(
        f"Checkpoint not found: {path}\n"
        f"Also looked for '{p.name}' in {CKPT_DIR}. "
        f"Download the checkpoints into {CKPT_DIR} (see README / Zenodo)."
    )


def resolve_dataset_paths(loader):
    """Re-anchor a loaded DataLoader's dataset paths to this repo's ``data/datasets``.

    The rnaglib ``RNADataset`` inside ``loader`` stores ``dataset_path`` (and the
    ``distances_path`` / ``bidict_path`` beside it) as ``<name>/dataset``. This
    rewrites all three to absolute paths under ``DATASET_DIR`` using the last two
    components (``<name>/dataset``) of the stored value, so the graphs are found
    no matter what the current working directory is. Modifies and returns the
    same ``loader``.
    """
    ds = loader.dataset
    name, sub = Path(ds.dataset_path).parts[-2:]      # (<name>, "dataset")
    abs_dataset = DATASET_DIR / name / sub
    if not abs_dataset.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {abs_dataset}\n"
            f"Download the datasets into {DATASET_DIR} (see README / Zenodo)."
        )
    ds.dataset_path = str(abs_dataset)
    ds.distances_path = abs_dataset / "distances.npz"
    ds.bidict_path = abs_dataset / "bidict.json"
    return loader


def load_dataloader(name_or_path):
    """Load a saved DataLoader and resolve its dataset paths.

    ``name_or_path`` may be a bare filename (``"gerna_test.pt"`` or
    ``"gerna_test"``), which is looked up under ``data/dataloaders``, or any
    path to a ``.pt`` file. The returned loader is ready to iterate from any
    working directory.
    """
    p = Path(name_or_path)
    if not p.suffix:
        p = p.with_suffix(".pt")
    if not p.is_absolute() and not p.exists():
        p = DATALOADER_DIR / p.name
    loader = torch.load(p, weights_only=False)
    return resolve_dataset_paths(loader)
