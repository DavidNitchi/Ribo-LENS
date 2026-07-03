"""
Predict RNA binding-site *residues* for each structure in a dataset and emit a
dictionary keyed by structure, with residue names in ``PDB.Chain.ResID`` format.

Motivation
----------
The training / evaluation scripts (train_ranking.py, run_ranking_training.py)
report aggregate metrics (edge AUPRC, per-structure MCC, ...). For applied use we
instead want to know *which residues* the model predicts as the binding site, not
just a score on anonymous labels. This script reuses the exact same machinery as
``run_ranking_training.greedy_pool_eval`` to obtain node-level predictions, then
maps each predicted node back to its residue name via the networkx RNA graph.

How a node-level prediction is produced
---------------------------------------
The model is an edge-pooling ranking head on top of a frozen (or fine-tuned) RGCN:

1. RGCN embeddings + a residue logit are concatenated into per-node features
   ``feat = [emb, res - res.mean()]``  (this is the 257-d pool input).
2. Greedy edge pooling runs for ``num_steps`` steps, each step contracting the
   single highest-scoring edge (``max_edge_contractions = 1``, ``min_edge_score = 0``).
3. Unpooling propagates each contracted edge's sigmoid score back down to its two
   incident residues. Residues never involved in a contraction get score 0.
4. A residue is predicted as a binding residue if its propagated score > threshold.

This is identical to the per-structure greedy evaluation used during training, so
the residues reported here are exactly the ones that drive the per-structure MCC.

Binding sites (grouped residues)
--------------------------------
Beyond the flat residue list, the output groups residues into *sites*. Because the
model coarsens the graph by contracting edges, the residues that end up inside the
same "super-node" are the model's notion of one contiguous binding site. We compose
the per-step cluster maps to recover, for each residue, the super-node it landed in,
then report each qualifying super-node (>= 2 residues, strongest member above
threshold) as a site under ``predicted_binding_sites``. Finally, sites that are
*adjacent* -- connected by an edge in the original graph -- are merged into one
site (union-find over that adjacency).

Residue-name mapping
--------------------
``GraphRepresentation.to_pyg`` builds the PyG node order from
``sorted(rna_graph.nodes())`` (see rnaglib .../represent/graph.py). Batching with
``Batch.from_data_list`` preserves each structure's internal node order, so for the
structure with ``data.batch == s``, local node ``i`` corresponds to
``sorted(batch_data['rna'][s].nodes())[i]``. rnaglib node IDs are already in
``pdbid.chain.position`` form.

Usage
-----
    python predict_binding_residues.py \
        --checkpoint cklpt_dir/<run>_best.pt \
        --data gerna_test.pt \
        --num-steps 3 --threshold 0.5 \
        --output predicted_binding_residues.json

``--data`` accepts a bare loader name from data/dataloaders/ (e.g. gerna_test.pt)
or an explicit path to a .pt loader. If ``--data`` is omitted, the test loader
recorded in the checkpoint's config is
used. Runs on CPU (the pooling code allocates CPU tensors internally, matching the
original training/eval scripts).
"""

import argparse
import json
from pathlib import Path

import torch
from torch_geometric.utils import remove_self_loops

from train_ranking import (
    LinearProjRGCN,
    PoolingModel,
    make_x_cluster,
    make_y_cluster,
)
from data_utils import load_dataloader, resolve_checkpoint


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_models(checkpoint_path: str, rgcn_checkpoint: str = None):
    """Rebuild the RGCN + pooling head from a ``*_best.pt`` training checkpoint.

    The checkpoint (saved by run_ranking_training.py) holds ``pool_state_dict``,
    an optional ``rgcn_state_dict`` (non-None only for backbone-trained runs), and
    the full ``config``. For frozen-backbone runs the RGCN weights are reloaded
    from the original RGCN checkpoint referenced in ``config['rgcn']['checkpoint']``
    (override with ``rgcn_checkpoint`` if that relative path is not valid here).
    """
    ckpt = torch.load(resolve_checkpoint(checkpoint_path), map_location="cpu",
                      weights_only=False)
    cfg = ckpt["config"]

    rgcn_cfg = cfg["rgcn"]
    rgcn_model = LinearProjRGCN(
        num_hidden_layers=rgcn_cfg["num_layers"],
        in_channels=rgcn_cfg["in_channels"],
        hidden_dim=rgcn_cfg["hidden_dim"],
        dropout=rgcn_cfg["dropout"],
    )
    if ckpt.get("rgcn_state_dict") is not None:
        # Backbone was fine-tuned; use the checkpoint's RGCN weights.
        rgcn_model.load_state_dict(ckpt["rgcn_state_dict"])
        rgcn_src = "checkpoint (fine-tuned backbone)"
    else:
        rgcn_path = resolve_checkpoint(rgcn_checkpoint or rgcn_cfg["checkpoint"])
        rgcn_model.load_state_dict(torch.load(rgcn_path, map_location="cpu"))
        rgcn_src = rgcn_path
    rgcn_model.eval()

    pool_cfg = cfg["pool"]
    pool_model = PoolingModel(
        in_channels=pool_cfg["in_channels"],
        min_edge_score=pool_cfg["min_edge_score"],
        max_edge_contractions=pool_cfg["max_edge_contractions"],
        hidden_dim=pool_cfg["hidden_dim"],
        dropout=pool_cfg["dropout"],
    )
    pool_model.load_state_dict(ckpt["pool_state_dict"])
    pool_model.eval()

    print(f"Loaded pooling head from: {checkpoint_path}")
    print(f"Loaded RGCN from:         {rgcn_src}")
    print(f"Checkpoint best epoch:    {ckpt.get('epoch', '?')}")
    return rgcn_model, pool_model, cfg


# ---------------------------------------------------------------------------
# Per-structure greedy node-level prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def _node_scores_for_structure(pool_model, emb, res, node_idx, edges_local,
                               y_s, num_steps: int):
    """Run greedy edge pooling on one structure.

    Mirrors the inner per-structure loop of
    ``run_ranking_training.greedy_pool_eval``: pool up to ``num_steps`` steps (or
    until no edges remain), then unpool a zero signal back to residue level so each
    residue receives the sigmoid score of the contraction it took part in (0 if it
    was never contracted). Note ``make_x_cluster`` weights features only by the
    label-count column (all ones), so the returned scores do not depend on the
    binding labels in ``y_s`` -- predictions are valid even on unlabeled inputs.

    Returns ``(scores, final_cluster)`` where ``scores`` is the per-residue score
    (length ``n_s``) and ``final_cluster`` maps each residue to the id of the
    coarsest super-node it ended up in. Residues sharing a ``final_cluster`` value
    were contracted together, i.e. predicted as the same contiguous site.
    """
    n_s = int(node_idx.shape[0])
    feat = torch.cat([emb[node_idx], res[node_idx]], dim=-1)
    bs = torch.zeros(n_s, dtype=torch.long)
    y_edges = torch.column_stack([y_s, torch.ones_like(y_s)])

    pool_infos = []
    cur_feat, cur_edges, cur_batch, cur_y = feat, edges_local, bs, y_edges

    for _ in range(num_steps):
        if cur_edges.shape[1] == 0:
            break
        edge_scores, _ = pool_model(cur_feat, cur_edges, cur_batch)
        _, new_edges, new_batch, info = pool_model.merge_edges(
            cur_feat, cur_edges, cur_batch, edge_scores
        )
        new_edges, _ = remove_self_loops(new_edges)
        new_feat = make_x_cluster(cur_feat, info.cluster, cur_y)
        new_y = make_y_cluster(cur_y, info.cluster)
        pool_infos.append(info)
        cur_feat, cur_edges, cur_batch, cur_y = new_feat, new_edges, new_batch, new_y

    if not pool_infos:
        return torch.zeros(n_s), torch.arange(n_s)

    # Per-residue score: unpool a zero signal down through every step.
    tmp = torch.zeros((cur_feat.shape[0], 1))
    for old_info in reversed(pool_infos):
        tmp, _, _ = pool_model.unpool(tmp, old_info, 1)
    scores = tmp.squeeze(1).cpu()

    # Final super-node id per residue: compose the step-wise cluster maps.
    # info.cluster[k] maps level-k node ids -> level-(k+1) super-node ids, so
    # threading the original residue ids through all of them yields the coarsest
    # cluster each residue belongs to.
    assign = pool_infos[0].cluster.clone()
    for info in pool_infos[1:]:
        assign = info.cluster[assign]
    return scores, assign.cpu()


def _group_into_sites(residue_names, scores, final_cluster, edges_local,
                      threshold: float) -> list:
    """Group predicted residues into contiguous binding sites.

    A "site" is a super-node (a group of residues the model contracted together)
    whose strongest member scores above ``threshold`` -- this filters out the
    low-score contractions the greedy pooler is forced to make (``min_edge_score``
    is 0, so it always contracts ``num_steps`` edges regardless of confidence).
    All residues of a qualifying super-node are reported, including any lower-score
    "bridge" residue that links two higher-score ones.

    Adjacent sites are then merged: if two qualifying super-nodes are connected by
    an edge in the original graph, they become a single site (via union-find over
    that adjacency). Returns sites sorted by ``max_score`` descending.
    """
    n_s = len(residue_names)

    # cluster id -> member local-node indices
    clusters = {}
    for i in range(n_s):
        clusters.setdefault(int(final_cluster[i]), []).append(i)

    # Qualifying super-nodes: contracted (size >= 2) and confidently scored.
    site_clusters = {
        cid: members for cid, members in clusters.items()
        if len(members) >= 2 and max(float(scores[m]) for m in members) > threshold
    }
    if not site_clusters:
        return []

    # Union-find to merge super-nodes joined by an original-graph edge.
    parent = {cid: cid for cid in site_clusters}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    src, dst = edges_local[0].tolist(), edges_local[1].tolist()
    for a, b in zip(src, dst):
        ca, cb = int(final_cluster[a]), int(final_cluster[b])
        if ca != cb and ca in site_clusters and cb in site_clusters:
            union(ca, cb)

    merged = {}
    for cid in site_clusters:
        merged.setdefault(find(cid), []).extend(site_clusters[cid])

    sites = []
    for members in merged.values():
        members_sorted = sorted(members, key=lambda m: float(scores[m]), reverse=True)
        member_scores = {residue_names[m]: float(scores[m]) for m in members_sorted}
        sites.append({
            "residues": [residue_names[m] for m in members_sorted],
            "size": len(members_sorted),
            "max_score": max(member_scores.values()),
            "mean_score": sum(member_scores.values()) / len(member_scores),
            "residue_scores": member_scores,
        })
    sites.sort(key=lambda s: s["max_score"], reverse=True)
    return sites


@torch.no_grad()
def predict_binding_residues(rgcn_model, pool_model, loader,
                             num_steps: int = 5, threshold: float = 0.5,
                             include_scores: bool = True) -> dict:
    """Predict binding residues for every structure in ``loader``.

    Returns ``{structure_name: entry}`` where ``entry`` contains
    ``predicted_binding_residues`` (residue names ``PDB.Chain.ResID`` with score
    above ``threshold``, sorted by score descending) plus some metadata, and -- if
    the dataset carries labels -- ``true_binding_residues`` for comparison.
    """
    rgcn_model.eval()
    pool_model.eval()

    # Greedy single-edge contraction per step (same as the eval-time config).
    saved_max = pool_model.max_edge_contractions
    saved_min = pool_model.min_edge_score
    pool_model.max_edge_contractions = 1
    pool_model.min_edge_score = 0.0

    results = {}
    unnamed_count = 0

    try:
        for batch_data in loader:
            data = batch_data["graph"]
            rna_graphs = batch_data["rna"]          # list of networkx graphs
            graph_paths = batch_data.get("graph_path", None) \
                if isinstance(batch_data, dict) else None
            num_structs = int(data.batch.max().item()) + 1

            # One RGCN pass over the whole (possibly batched) graph.
            emb = rgcn_model.compute_embeddings(
                data.x, data.edge_index, data.edge_attr, data.batch
            )
            res = rgcn_model.output_proj(emb, data.edge_index, data.edge_attr)
            res = res - res.mean()

            for s in range(num_structs):
                node_mask = (data.batch == s)
                node_idx = node_mask.nonzero(as_tuple=True)[0]
                n_s = int(node_idx.shape[0])

                # Structure name: prefer the graph file stem (e.g. '8i45_A').
                if graph_paths is not None and s < len(graph_paths) \
                        and graph_paths[s] is not None:
                    struct_name = Path(graph_paths[s]).stem
                elif s < len(rna_graphs) and getattr(rna_graphs[s], "name", None):
                    struct_name = rna_graphs[s].name
                else:
                    struct_name = f"unnamed_{unnamed_count}"
                    unnamed_count += 1

                # PyG node order == sorted(rna_graph.nodes()); names are PDB.Chain.ResID.
                rna_graph = rna_graphs[s]
                residue_names = sorted(rna_graph.nodes())
                if len(residue_names) != n_s:
                    raise RuntimeError(
                        f"[{struct_name}] node count mismatch: PyG has {n_s} nodes "
                        f"but the networkx graph has {len(residue_names)}. The "
                        f"sorted-node mapping cannot be trusted; aborting."
                    )

                y_s = (data.y[node_idx].float()
                       if getattr(data, "y", None) is not None
                       else torch.zeros(n_s))

                if n_s < 2:
                    entry = {
                        "predicted_binding_residues": [],
                        "num_predicted": 0,
                        "predicted_binding_sites": [],
                        "num_sites": 0,
                        "num_residues": n_s,
                        "num_steps": num_steps,
                        "threshold": threshold,
                        "note": "structure too small to pool",
                    }
                    results[struct_name] = entry
                    continue

                # Edges restricted to this structure, remapped to local indices.
                g2l = torch.full((data.x.shape[0],), -1, dtype=torch.long)
                g2l[node_idx] = torch.arange(n_s)
                edge_mask = node_mask[data.edge_index[0]] & node_mask[data.edge_index[1]]
                edges_local = g2l[data.edge_index[:, edge_mask]]

                scores, final_cluster = _node_scores_for_structure(
                    pool_model, emb, res, node_idx, edges_local, y_s, num_steps
                )
                preds_bin = scores > threshold

                residue_scores = {residue_names[i]: float(scores[i]) for i in range(n_s)}
                predicted = [residue_names[i] for i in range(n_s) if bool(preds_bin[i])]
                predicted.sort(key=lambda r: residue_scores[r], reverse=True)

                sites = _group_into_sites(
                    residue_names, scores, final_cluster, edges_local, threshold
                )

                entry = {
                    "predicted_binding_residues": predicted,
                    "num_predicted": len(predicted),
                    "predicted_binding_sites": [
                        {k: v for k, v in s.items() if include_scores or k != "residue_scores"}
                        for s in sites
                    ],
                    "num_sites": len(sites),
                    "num_residues": n_s,
                    "num_steps": num_steps,
                    "threshold": threshold,
                }
                if include_scores:
                    entry["residue_scores"] = residue_scores
                if getattr(data, "y", None) is not None:
                    entry["true_binding_residues"] = [
                        residue_names[i] for i in range(n_s) if float(y_s[i]) > 0.5
                    ]
                results[struct_name] = entry
    finally:
        pool_model.max_edge_contractions = saved_max
        pool_model.min_edge_score = saved_min

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict binding-site residues (PDB.Chain.ResID) per structure."
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Path to a *_best.pt checkpoint from run_ranking_training.py")
    parser.add_argument("--data", default=None,
                        help="Loader name under data/dataloaders/ (e.g. gerna_test.pt) "
                             "or a path to a saved DataLoader .pt. "
                             "Defaults to config['data']['test'] in the checkpoint.")
    parser.add_argument("--rgcn-checkpoint", default=None,
                        help="Override path to the frozen RGCN checkpoint "
                             "(if the relative path in the config is not valid here).")
    parser.add_argument("--num-steps", type=int, default=5,
                        help="Greedy pooling budget (residues ~= 2 * num_steps). Default 5.")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Score threshold for calling a residue a binding site. Default 0.5.")
    parser.add_argument("--output", default="predicted_binding_residues.json",
                        help="Where to write the prediction dictionary (JSON).")
    parser.add_argument("--no-scores", action="store_true",
                        help="Do not include the full per-residue score map in the output.")
    args = parser.parse_args()

    rgcn_model, pool_model, cfg = load_models(args.checkpoint, args.rgcn_checkpoint)

    data_path = args.data or cfg["data"]["test"]
    print(f"\nLoading data loader: {data_path}")
    loader = load_dataloader(data_path)
    print(f"  {len(loader)} batches\n")

    print(f"Predicting binding residues (num_steps={args.num_steps}, "
          f"threshold={args.threshold})...")
    results = predict_binding_residues(
        rgcn_model, pool_model, loader,
        num_steps=args.num_steps, threshold=args.threshold,
        include_scores=not args.no_scores,
    )

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    # Brief summary.
    print(f"\nWrote predictions for {len(results)} structures to {args.output}\n")
    print(f"{'structure':>16}  {'#sites':>6}  {'#pred':>6}  {'#true':>6}  {'#res':>6}")
    for name, e in results.items():
        n_true = len(e.get("true_binding_residues", [])) if "true_binding_residues" in e else "-"
        print(f"{name:>16}  {e.get('num_sites', 0):>6}  {e['num_predicted']:>6}  "
              f"{str(n_true):>6}  {e['num_residues']:>6}")


if __name__ == "__main__":
    main()
