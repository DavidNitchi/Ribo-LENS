"""
Training driver for the edge-pooling ranking head on a pretrained RGCN backbone.

``main()`` sweeps over backbone/pooling-head seeds (and any other hyperparameters
set in the loops); each run trains the pooling head with ``make_config``'s
settings, then runs a final evaluation:
  - edge-level AUPRC at iteration 0 (no pooling), and
  - a per-structure greedy-pooling sweep over several step budgets (MCC, F1, ...).
The backbone can optionally be fine-tuned via a warmup-then-unfreeze schedule
(``train_backbone``); by default it stays frozen.

Model architectures and the core training/eval routines are imported from
train_ranking.py. This module also defines the evaluation functions
(``edge_ranking_val``, ``greedy_pool_eval``) reused by run_ranking_testing.py
and predict_binding_residues.py.

Outputs (written to ``config['output']['save_dir']``):
    {run_name}_log.jsonl     - one JSON record per epoch (append-only)
    {run_name}_summary.json  - final summary with edge AUPRC + greedy MCC sweep
    {run_name}_best.pt       - best checkpoint by the chosen val selection metric
"""

import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    f1_score,
)
from torch_geometric.utils import remove_self_loops

from train_ranking import simpleRGCN, LinearProjRGCN
from train_ranking import (
    PoolingModel,
    run_epoch_RGCNPool_ranking,
    make_edge_labels_percents,
    make_x_cluster,
    make_y_cluster,
    edge_bce_loss,
)
from data_utils import load_dataloader, resolve_checkpoint


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def make_config(rgcn_seed, pool_seed, dropout=0.0, train_rgcn=False, pos_edge_threshold=0.5,
                val_select_metric='auprc'):
    """Build the nested config dict for a single training run.

    ``rgcn_seed`` selects which pretrained backbone checkpoint to load (its seed
    is baked into the checkpoint filename); ``pool_seed`` seeds the pooling head.
    ``train_rgcn`` toggles backbone fine-tuning, ``dropout`` sets the pooling
    head dropout, and ``pos_edge_threshold`` is the soft-label cutoff above which
    an edge counts as positive when computing validation AUPRC. The resulting
    ``run_name`` (and hence all output filenames) encodes these choices so runs
    do not collide. See the returned dict's sub-sections (``rgcn``, ``pool``,
    ``training``, ``greedy_eval``, ``data``, ``output``) for the full settings.
    """
    # Which validation metric selects the best checkpoint:
    #   'auprc' -> maximise validation global edge AUPRC (needs pos_edge_threshold)
    #   'bce'   -> minimise validation edge BCE (threshold-free; tends to generalise)
    val_select_metric = val_select_metric.lower()
    if val_select_metric not in ('auprc', 'bce'):
        raise ValueError(
            f"val_select_metric must be 'auprc' or 'bce', got {val_select_metric!r}")

    if train_rgcn:
        train_str = "train"
    else:
        train_str = "frozen"

    dropout_str = f"{dropout:.2e}"
    threshold_str = f"{pos_edge_threshold:.2e}"
    # Tag BCE-selected runs so they don't collide with the AUPRC-selected run that
    # shares the same hyperparameters; AUPRC runs keep the original name.
    sel_tag = "" if val_select_metric == 'auprc' else "_selBCE"
    return {
        'seed': pool_seed,
        'rgcn': {
            'num_layers': 2,
            'in_channels': 644,
            'hidden_dim': 256,
            # If you plan to fine-tune the RGCN, set this to match the rate the
            # checkpoint was trained with (e.g., 0.5). Frozen-only runs can leave
            # it at 0.0 since the model is in eval() anyway.
            'dropout': 0.5,
            'checkpoint': (
                'data/model_ckpts/'
                'RGCNx2hidden-dim256-GraphNorm-Do-5e-1_chimeraX-4A_'
                f"10patience-saveEp1_seed{rgcn_seed}_best_val_AUPRC.pt"
            ),
        },
        'pool': {
            'in_channels': 257,
            'min_edge_score': 0.5,
            'max_edge_contractions': 1,
            'hidden_dim': 256,
            'dropout': dropout,
        },
        'training': {
            'max_epochs': 100,
            'patience': 10,
            'num_iters': 3,
            'pool_lr': 1e-4,
            'pool_weight_decay': 1e-5,
            'pos_edge_threshold': pos_edge_threshold,
            'val_select_metric': val_select_metric,   # 'auprc' (max) or 'bce' (min)

            # --- RGCN warmup/unfreeze ---
            'train_backbone': train_rgcn,       # master switch for joint training
            'warmup_epochs': 5,           # only used if train_backbone=True
            'rgcn_lr': 1e-4,               # rate applied to RGCN after warmup
        },
        'greedy_eval': {
            'steps': [1, 2, 3, 4, 5, 6],
            'per_struct_steps': [3, 5],
            'threshold': 0.5,
        },
        'data': {
            # Loader filenames under data/dataloaders/. They are opened with
            # data_utils.load_dataloader, which resolves each loader's graph data
            # under data/datasets/ regardless of the working directory.
            'train': 'gerna_train.pt',
            'val':   'gerna_val.pt',
            'test':  'gerna_test.pt',
            # Alternative held-out test sets (swap into 'test'):
            #'test': 'apo_test.pt',
            #'test': 'holo_test.pt',
            #'test': 'robin_rhofold_rnas.pt',
            #'test': '6XRZ_strucutre.pt',
            #'test': '9EOW_structure.pt',
        },
        'output': {
            'save_dir': './sweep_bce_ranking/',
            'run_name': f"ranking_{train_str}RGCN-seed{rgcn_seed}_v2_seed{pool_seed}_Do{dropout_str}_posT{threshold_str}{sel_tag}",
        },
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


@torch.no_grad()
def edge_ranking_val(rgcn_model, pool_model, loader, pos_threshold: float = 0.5) -> dict:
    """Budget-free validation: edge-level AUPRC at iteration 0 (no pooling)."""
    rgcn_model.eval()
    pool_model.eval()

    logits_all, targets_all, struct_ids_all = [], [], []
    struct_offset = 0

    for batch_data in loader:
        data = batch_data['graph']
        emb = rgcn_model.compute_embeddings(
            data.x, data.edge_index, data.edge_attr, data.batch
        )
        res = rgcn_model.output_proj(emb, data.edge_index, data.edge_attr)
        res = res - res.mean()
        feat = torch.cat([emb, res], dim=-1)

        _, logits = pool_model(feat, data.edge_index, data.batch)

        y_edges = torch.column_stack([data.y, torch.ones_like(data.y)])
        targets = make_edge_labels_percents(data.edge_index, y_edges)

        edge_struct = data.batch[data.edge_index[0]] + struct_offset
        struct_offset += int(data.batch.max().item()) + 1

        logits_all.append(logits.detach().cpu())
        targets_all.append(targets.detach().cpu())
        struct_ids_all.append(edge_struct.detach().cpu())

    logits_t = torch.cat(logits_all)
    targets_t = torch.cat(targets_all)
    logits = logits_t.numpy()
    targets = targets_t.numpy()
    struct_ids = torch.cat(struct_ids_all).numpy()

    # Threshold-free edge BCE over all val edges (soft targets in [0, 1]); identical
    # to the BCE 'anchor' used in training. Usable as a model-selection criterion.
    edge_bce = float(edge_bce_loss(logits_t, targets_t))

    pos = (targets >= pos_threshold).astype(int)

    if pos.sum() > 0 and (1 - pos).sum() > 0:
        global_auprc = float(average_precision_score(pos, logits))
    else:
        global_auprc = float('nan')

    per_struct = []
    for sid in np.unique(struct_ids):
        m = struct_ids == sid
        if pos[m].sum() > 0 and (1 - pos[m]).sum() > 0:
            per_struct.append(float(average_precision_score(pos[m], logits[m])))

    mean_per_struct = float(np.mean(per_struct)) if per_struct else float('nan')

    return {
        'global_edge_auprc': global_auprc,
        'mean_per_struct_edge_auprc': mean_per_struct,
        'edge_bce': edge_bce,
        'num_evaluable_structs': len(per_struct),
        'n_edges': int(len(logits)),
        'pos_frac': float(pos.mean()),
    }


@torch.no_grad()
def greedy_pool_eval(rgcn_model, pool_model, loader,
                     num_steps_list, per_struct_steps=None,
                     threshold: float = 0.5) -> dict:
    """Per-structure greedy pooling, evaluated at multiple step counts.

    Aggregate metrics are computed at every K in num_steps_list and stored
    under the integer key K. For K in per_struct_steps, additionally save
    a {structure_name: metrics} dict under metrics['per_structure'][K].
    Structure names come from batch_data['graph_path'][s].stem.
    """
    if per_struct_steps is None:
        per_struct_steps = []
    for k in per_struct_steps:
        if k not in num_steps_list:
            raise ValueError(
                f"per_struct_steps contains K={k} not in num_steps_list"
            )

    rgcn_model.eval()
    pool_model.eval()

    saved_max = pool_model.max_edge_contractions
    saved_min = pool_model.min_edge_score
    pool_model.max_edge_contractions = 1
    pool_model.min_edge_score = 0.0

    max_steps = max(num_steps_list)
    preds_per_k = {k: [] for k in num_steps_list}
    targets_per_k = {k: [] for k in num_steps_list}
    per_struct_preds = {k: {} for k in per_struct_steps}
    per_struct_targets = {k: {} for k in per_struct_steps}

    unnamed_count = 0  # fallback for structures missing graph_path

    for batch_data in loader:
        data = batch_data['graph']
        num_structs = int(data.batch.max().item()) + 1

        # graph_path may live on the batch dict or on the Data object
        if isinstance(batch_data, dict):
            graph_paths = batch_data.get('graph_path', None)
        else:
            graph_paths = getattr(batch_data, 'graph_path', None)

        # Single RGCN pass over the whole batched graph
        emb = rgcn_model.compute_embeddings(
            data.x, data.edge_index, data.edge_attr, data.batch
        )
        res = rgcn_model.output_proj(emb, data.edge_index, data.edge_attr)
        res = res - res.mean()

        for s in range(num_structs):
            node_mask = (data.batch == s)
            node_idx = node_mask.nonzero(as_tuple=True)[0]
            n_s = int(node_idx.shape[0])
            if n_s < 2:
                continue

            # Resolve structure name (e.g., '7mkt_A')
            if graph_paths is not None and s < len(graph_paths):
                struct_name = Path(graph_paths[s]).stem
            else:
                struct_name = f"unnamed_{unnamed_count}"
                unnamed_count += 1

            g2l = torch.full((data.x.shape[0],), -1, dtype=torch.long)
            g2l[node_idx] = torch.arange(n_s)

            edge_mask = node_mask[data.edge_index[0]] & node_mask[data.edge_index[1]]
            edges_local = g2l[data.edge_index[:, edge_mask]]

            feat = torch.cat([emb[node_idx], res[node_idx]], dim=-1)
            bs = torch.zeros(n_s, dtype=torch.long)
            y_s = data.y[node_idx]
            y_edges = torch.column_stack([y_s, torch.ones_like(y_s)])

            pool_infos = []
            cur_feat, cur_edges, cur_batch, cur_y = feat, edges_local, bs, y_edges

            for step in range(1, max_steps + 1):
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
                cur_feat, cur_edges, cur_batch, cur_y = (
                    new_feat, new_edges, new_batch, new_y
                )

                if step in num_steps_list:
                    tmp = torch.zeros((cur_feat.shape[0], 1))
                    for old_info in reversed(pool_infos):
                        tmp, _, _ = pool_model.unpool(tmp, old_info, 1)
                    preds_struct = tmp.squeeze(1).cpu()
                    targets_struct = y_s.cpu()

                    preds_per_k[step].append(preds_struct)
                    targets_per_k[step].append(targets_struct)

                    if step in per_struct_steps:
                        per_struct_preds[step][struct_name] = preds_struct
                        per_struct_targets[step][struct_name] = targets_struct

    pool_model.max_edge_contractions = saved_max
    pool_model.min_edge_score = saved_min

    # Aggregate metrics — same as before, integer keys at top level
    metrics = {}
    for k in num_steps_list:
        if not preds_per_k[k]:
            metrics[k] = {'note': 'no structures completed step k'}
            continue
        preds = torch.cat(preds_per_k[k]).numpy()
        targets = torch.cat(targets_per_k[k]).long().numpy()
        preds_bin = (preds > threshold).astype(int)

        if preds_bin.sum() > 0 and targets.sum() > 0:
            mcc = float(matthews_corrcoef(targets, preds_bin))
            prec = float(precision_score(targets, preds_bin, zero_division=0))
            rec  = float(recall_score(targets, preds_bin, zero_division=0))
            f1   = float(f1_score(targets, preds_bin, zero_division=0))
            auprc = float(average_precision_score(targets, preds_bin))
        else:
            mcc = prec = rec = f1 = auprc = 0.0

        metrics[k] = {
            'mcc': mcc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'auprc': auprc,
            'n_pred_positive': int(preds_bin.sum()),
            'n_true_positive': int(targets.sum()),
            'n_structures': len(preds_per_k[k]),
        }

    # Per-structure metrics
    per_struct_metrics = {}
    for k in per_struct_steps:
        per_struct_metrics[k] = {}
        for name, preds_t in per_struct_preds[k].items():
            targets_t = per_struct_targets[k][name]
            preds_bin = (preds_t.numpy() > threshold).astype(int)
            targets_np = targets_t.long().numpy()

            if preds_bin.sum() > 0 and targets_np.sum() > 0:
                mcc = float(matthews_corrcoef(targets_np, preds_bin))
            else:
                mcc = 0.0

            per_struct_metrics[k][name] = {
                'mcc': mcc,
                'precision': float(precision_score(targets_np, preds_bin, zero_division=0)),
                'recall': float(recall_score(targets_np, preds_bin, zero_division=0)),
                'f1': float(f1_score(targets_np, preds_bin, zero_division=0)),
                'auprc': float(average_precision_score(targets_np, preds_bin)),
                'n_nodes': int(len(targets_np)),
                'n_true_positive': int(targets_np.sum()),
                'n_pred_positive': int(preds_bin.sum()),
            }

    metrics['per_structure'] = per_struct_metrics
    return metrics


def log_jsonl(path: Path, record: dict) -> None:
    with open(path, 'a') as f:
        f.write(json.dumps(record) + '\n')


def fmt_metrics_line(epoch: int, train_loss: float, val: dict,
                     best: float, elapsed: float, select_metric: str = 'auprc') -> str:
    return (f"[ep {epoch:3d}]  train_loss={train_loss:8.4f}  "
            f"val global_AUPRC={val['global_edge_auprc']:.4f} "
            f"BCE={val['edge_bce']:.4f}  "
            f"best({select_metric})={best:.4f}  ({elapsed:5.1f}s)")


def print_greedy_table(name: str, sweep: dict) -> None:
    print(f"\n{name} greedy sweep:")
    print(f"  {'K':>3}  {'MCC':>7}  {'Prec':>7}  {'Rec':>7}  {'F1':>7}  "
          f"{'AUPRC':>7}  {'#pred+':>7}  {'#true+':>7}  {'#struct':>7}")
    for k, m in sweep.items():
        if k == 'per_structure':       # <-- new
            continue                    # <-- new
        if 'note' in m:
            print(f"  {k:>3}  {m['note']}")
            continue
        print(f"  {k:>3}  {m['mcc']:>7.4f}  {m['precision']:>7.4f}  "
              f"{m['recall']:>7.4f}  {m['f1']:>7.4f}  "
              f"{m['auprc']:>7.4f}  "
              f"{m['n_pred_positive']:>7d}  {m['n_true_positive']:>7d}  "
              f"{m['n_structures']:>7d}")
        
def print_per_struct_summary(name: str, per_struct: dict) -> None:
    if not per_struct:
        return
    print(f"\n{name} per-structure metrics summary:")
    for k, struct_metrics in per_struct.items():
        if not struct_metrics:
            continue
        mccs = [m['mcc'] for m in struct_metrics.values()]
        precs = [m['precision'] for m in struct_metrics.values()]
        recs  = [m['recall']    for m in struct_metrics.values()]
        auprcs = [m['auprc'] for m in struct_metrics.values()]
        n = len(mccs)
        # find best/worst by MCC for sanity inspection
        best = max(struct_metrics.items(), key=lambda kv: kv[1]['mcc'])
        worst = min(struct_metrics.items(), key=lambda kv: kv[1]['mcc'])
        print(f"  K={k}  (n={n})")
        print(f"    MCC:       mean={np.mean(mccs):.3f}  std={np.std(mccs):.3f}  "
              f"min={np.min(mccs):.3f}  max={np.max(mccs):.3f}")
        print(f"    precision: mean={np.mean(precs):.3f}  std={np.std(precs):.3f}")
        print(f"    recall:    mean={np.mean(recs):.3f}   std={np.std(recs):.3f}")
        print(f"    auprc:    mean={np.mean(auprcs):.3f}   std={np.std(auprcs):.3f}")
        print(f"    best:  {best[0]:>10s}  MCC={best[1]['mcc']:.3f}  "
              f"prec={best[1]['precision']:.3f}  rec={best[1]['recall']:.3f}")
        print(f"    worst: {worst[0]:>10s}  MCC={worst[1]['mcc']:.3f}  "
              f"prec={worst[1]['precision']:.3f}  rec={worst[1]['recall']:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Model-selection criterion(s) to run. 'auprc' = maximise val global edge AUPRC
    # (original behaviour), 'bce' = minimise threshold-free val edge BCE. Set to a
    # single value (e.g. ['bce']) to run just one, or both to compare them.
    val_select_metrics = ['auprc']
    for conf_rgcn_seed in [42, 43, 44]:
        for conf_pool_seed in [1, 2, 3]:
            for conf_dropout in [0.0]:
                for conf_train_rgcn_flag in [False]:
                    for conf_pos_threshold_edges in [0.50]:
                        for conf_val_select_metric in val_select_metrics:
                            for alpha in [1.0]:
                                cfg = make_config(conf_rgcn_seed, conf_pool_seed, conf_dropout,
                                                conf_train_rgcn_flag, conf_pos_threshold_edges,
                                                val_select_metric=conf_val_select_metric)
                                set_seeds(cfg['seed'])

                                out_dir = Path(cfg['output']['save_dir'])
                                out_dir.mkdir(parents=True, exist_ok=True)
                                run = cfg['output']['run_name']

                                log_path = out_dir / f"{run}_log.jsonl"
                                summary_path = out_dir / f"{run}_summary.json"
                                best_ckpt_path = out_dir / f"{run}_best.pt"

                                if log_path.exists():
                                    log_path.unlink()

                                print(f"=== Run: {run} ===")
                                print(f"Output: {out_dir}\n")

                                log_jsonl(log_path, {
                                    'event': 'config',
                                    'config': cfg,
                                    'timestamp': datetime.now().isoformat(),
                                })

                                # ------------------------------ data --------------------------------
                                print("Loading data...")
                                train_loader = load_dataloader(cfg['data']['train'])
                                train_loader.shuffle = True
                                val_loader   = load_dataloader(cfg['data']['val'])
                                test_loader  = load_dataloader(cfg['data']['test'])
                                print(f"  train batches: {len(train_loader)}")
                                print(f"  val batches:   {len(val_loader)}")
                                print(f"  test batches:  {len(test_loader)}\n")

                                # ----------------------------- models -------------------------------
                                rgcn_cfg = cfg['rgcn']
                                train_cfg = cfg['training']

                                print(f"Loading RGCN from: {rgcn_cfg['checkpoint']}")
                                rgcn_model = LinearProjRGCN(
                                    num_hidden_layers=rgcn_cfg['num_layers'],
                                    in_channels=rgcn_cfg['in_channels'],
                                    hidden_dim=rgcn_cfg['hidden_dim'],
                                    dropout=rgcn_cfg['dropout'],
                                )
                                rgcn_model.load_state_dict(
                                    torch.load(resolve_checkpoint(rgcn_cfg['checkpoint'])))

                                for p in rgcn_model.parameters():
                                    p.requires_grad = False
                                rgcn_model.eval()
                                print("  RGCN frozen, eval mode")
                                if train_cfg['train_backbone']:
                                    print(f"  RGCN will unfreeze at epoch {train_cfg['warmup_epochs']} "
                                        f"(lr={train_cfg['rgcn_lr']})")

                                pool_cfg = cfg['pool']
                                pool_model = PoolingModel(
                                    in_channels=pool_cfg['in_channels'],
                                    min_edge_score=pool_cfg['min_edge_score'],
                                    max_edge_contractions=pool_cfg['max_edge_contractions'],
                                    hidden_dim=pool_cfg['hidden_dim'],
                                    dropout=pool_cfg['dropout'],
                                )
                                n_pool_params = sum(p.numel() for p in pool_model.parameters())
                                print(f"  Pool model: {n_pool_params:,} trainable params\n")

                                # --------------------------- optimizers -----------------------------
                                pool_optimizer = optim.Adam(
                                    pool_model.parameters(),
                                    lr=train_cfg['pool_lr'],
                                    weight_decay=train_cfg['pool_weight_decay'],
                                )
                                rgcn_optimizer = None
                                backbone_unfrozen = False

                                # ----------------------------- loop ---------------------------------
                                # Model selection: AUPRC is maximised, BCE is minimised.
                                select_metric = train_cfg['val_select_metric']
                                maximize = (select_metric == 'auprc')
                                select_key = 'global_edge_auprc' if maximize else 'edge_bce'
                                best_metric = -float('inf') if maximize else float('inf')
                                best_epoch = -1
                                best_val_metrics = None   # full val dict at the selected epoch
                                epochs_since_best = 0
                                last_epoch = -1

                                print(f"Training: max {train_cfg['max_epochs']} epochs, "
                                    f"patience {train_cfg['patience']}, "
                                    f"num_iters {train_cfg['num_iters']}\n")
                                t_start = time.time()

                                for epoch in range(train_cfg['max_epochs']):
                                    last_epoch = epoch
                                    t0 = time.time()

                                    # Optional RGCN unfreeze at end of warmup
                                    if (train_cfg['train_backbone']
                                            and not backbone_unfrozen
                                            and epoch >= train_cfg['warmup_epochs']):
                                        print(f"\n=== Unfreezing RGCN at epoch {epoch} "
                                            f"(lr={train_cfg['rgcn_lr']}) ===")
                                        for p in rgcn_model.parameters():
                                            p.requires_grad = True
                                        rgcn_optimizer = optim.Adam(
                                            rgcn_model.parameters(), lr=train_cfg['rgcn_lr']
                                        )
                                        backbone_unfrozen = True
                                        log_jsonl(log_path, {
                                            'event': 'unfreeze_rgcn',
                                            'epoch': epoch,
                                            'rgcn_lr': train_cfg['rgcn_lr'],
                                            'timestamp': datetime.now().isoformat(),
                                        })

                                    train_loss = run_epoch_RGCNPool_ranking(
                                        rgcn_model, pool_model, train_loader,
                                        num_iters=train_cfg['num_iters'],
                                        pool_optimizer=pool_optimizer,
                                        rgcn_optimizer=rgcn_optimizer if backbone_unfrozen else None,
                                        train_backbone=backbone_unfrozen,
                                    )

                                    val = edge_ranking_val(
                                        rgcn_model, pool_model, val_loader,
                                        pos_threshold=train_cfg['pos_edge_threshold'],
                                    )

                                    metric = val[select_key]
                                    improved = (metric > best_metric) if maximize else (metric < best_metric)
                                    if improved:
                                        best_metric = metric
                                        best_epoch = epoch
                                        best_val_metrics = val
                                        epochs_since_best = 0
                                        torch.save({
                                            'epoch': epoch,
                                            'pool_state_dict': pool_model.state_dict(),
                                            # Save the RGCN for ANY backbone-training run, not only once it
                                            # has unfrozen. If the best epoch lands during warmup the RGCN is
                                            # still the (frozen) original here; we must restore THAT at final
                                            # eval, not the later, drifted weights. Keying off the runtime
                                            # `backbone_unfrozen` flag dropped it whenever best_epoch <
                                            # warmup_epochs, so final eval ran a mismatched RGCN. Frozen-only
                                            # runs keep None (the backbone never changes).
                                            'rgcn_state_dict': (
                                                rgcn_model.state_dict()
                                                if train_cfg['train_backbone'] else None
                                            ),
                                            'val_metrics': val,
                                            'config': cfg,
                                        }, best_ckpt_path)
                                    else:
                                        epochs_since_best += 1

                                    elapsed = time.time() - t0
                                    print(fmt_metrics_line(epoch, float(train_loss), val, best_metric,
                                                        elapsed, select_metric))
                                    if improved:
                                        print(f"           ^ new best, saved")

                                    log_jsonl(log_path, {
                                        'event': 'epoch',
                                        'epoch': epoch,
                                        'train_loss': float(train_loss),
                                        'val_metrics': val,
                                        'best_metric': best_metric,
                                        'best_epoch': best_epoch,
                                        'improved': improved,
                                        'backbone_unfrozen': backbone_unfrozen,
                                        'elapsed_sec': elapsed,
                                        'timestamp': datetime.now().isoformat(),
                                    })

                                    if epochs_since_best >= train_cfg['patience']:
                                        print(f"\n=== Early stop: no improvement for "
                                            f"{train_cfg['patience']} epochs ===")
                                        break

                                total_time = time.time() - t_start

                                # # --------------------------- final eval -----------------------------
                                print(f"\nTraining done in {total_time:.1f}s "
                                    f"({last_epoch + 1} epochs run)")
                                print(f"Best val {select_metric} ({'max' if maximize else 'min'}): "
                                    f"{best_metric:.4f} at epoch {best_epoch}")

                                final_val = final_test = None
                                val_greedy = test_greedy = None

                                if best_ckpt_path.exists():
                                    print(f"\nLoading best checkpoint for final eval...")
                                    ckpt = torch.load(best_ckpt_path)
                                    pool_model.load_state_dict(ckpt['pool_state_dict'])
                                    if ckpt.get('rgcn_state_dict') is not None:
                                        rgcn_model.load_state_dict(ckpt['rgcn_state_dict'])

                                    print("  edge AUPRC (val)...")
                                    final_val = edge_ranking_val(
                                        rgcn_model, pool_model, val_loader,
                                        pos_threshold=train_cfg['pos_edge_threshold'],
                                    )
                                    print("  edge AUPRC (test)...")
                                    final_test = edge_ranking_val(
                                        rgcn_model, pool_model, test_loader,
                                        pos_threshold=train_cfg['pos_edge_threshold'],
                                    )
                                    print(f"  greedy sweep K={cfg['greedy_eval']['steps']} (val)...")
                                    val_greedy = greedy_pool_eval(
                                        rgcn_model, pool_model, val_loader,
                                        num_steps_list=cfg['greedy_eval']['steps'],
                                        per_struct_steps=cfg['greedy_eval']['per_struct_steps'],
                                        threshold=cfg['greedy_eval']['threshold'],
                                    )
                                    print(f"  greedy sweep K={cfg['greedy_eval']['steps']} (test)...")
                                    test_greedy = greedy_pool_eval(
                                        rgcn_model, pool_model, test_loader,
                                        num_steps_list=cfg['greedy_eval']['steps'],
                                        per_struct_steps=cfg['greedy_eval']['per_struct_steps'],
                                        threshold=cfg['greedy_eval']['threshold'],
                                    )

                                # AUPRC/BCE at the SELECTED epoch (recorded live). Keeping
                                # best_val_edge_auprc as the AUPRC-at-best-epoch — regardless of
                                # which criterion selected it — preserves its meaning for
                                # downstream tooling and the best_val-vs-final_val reload check.
                                best_vm = best_val_metrics or {}
                                summary = {
                                    'run_name': run,
                                    'config': cfg,
                                    'best_epoch': best_epoch,
                                    'val_select_metric': select_metric,
                                    'best_val_selection_value': best_metric,
                                    'best_val_edge_auprc': best_vm.get('global_edge_auprc', float('nan')),
                                    'best_val_edge_bce': best_vm.get('edge_bce', float('nan')),
                                    'total_epochs_run': last_epoch + 1,
                                    'total_time_sec': total_time,
                                    'backbone_unfrozen_at_end': backbone_unfrozen,
                                    'final_val_metrics': final_val,
                                    'final_test_metrics': final_test,
                                    'val_greedy_sweep':  val_greedy,
                                    'test_greedy_sweep': test_greedy,
                                    'best_ckpt_path': str(best_ckpt_path),
                                    'log_path': str(log_path),
                                    'timestamp': datetime.now().isoformat(),
                                }
                                with open(summary_path, 'w') as f:
                                    json.dump(summary, f, indent=2)

                                # ---------------------------- print ---------------------------------
                                print("\n=== FINAL SUMMARY ===")
                                print(f"Best epoch: {best_epoch}")
                                if final_val is not None:
                                    print(f"Val  edge AUPRC:   global={final_val['global_edge_auprc']:.4f}  "
                                        f"per-struct={final_val['mean_per_struct_edge_auprc']:.4f}")
                                    print(f"Test edge AUPRC:   global={final_test['global_edge_auprc']:.4f}  "
                                        f"per-struct={final_test['mean_per_struct_edge_auprc']:.4f}")
                                    gap = (final_val['mean_per_struct_edge_auprc']
                                        - final_val['global_edge_auprc'])
                                    print(f"Val calibration gap (per-struct - global): {gap:+.4f}")

                                if val_greedy is not None:
                                    print_greedy_table('Val', val_greedy)
                                    print_per_struct_summary('Val', val_greedy.get('per_structure', {}))
                                if test_greedy is not None:
                                    print_greedy_table('Test', test_greedy)
                                    print_per_struct_summary('Test', test_greedy.get('per_structure', {}))

                                print(f"\nSummary:    {summary_path}")
                                print(f"Epoch log:  {log_path}")
                                print(f"Best ckpt:  {best_ckpt_path}")


if __name__ == '__main__':
    main()