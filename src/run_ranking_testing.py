"""
Standalone evaluation of already-trained ranking-head checkpoints on a test set.

For each (rgcn_seed, pool_seed) combination, this loads the matching
``{run_name}_best.pt`` checkpoint produced by run_ranking_training.py from the
run's ``save_dir`` and re-runs the same final evaluation used at the end of
training -- edge-level AUPRC plus the per-structure greedy-pooling sweep -- on
the test loader, writing a ``TESTING_{run_name}_summary.json`` per run.

Unlike run_ranking_training.py this does no training; it exists to (re)compute
test metrics from saved checkpoints without repeating a training run. The config
(seeds swept, dataset paths, save directory) comes from ``make_config``, so it
must match the settings the checkpoints were trained with. The evaluation
functions themselves are imported from run_ranking_training.py.
"""

from run_ranking_training import edge_ranking_val, greedy_pool_eval, print_greedy_table, print_per_struct_summary, set_seeds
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
)
from run_ranking_training import make_config
from data_utils import load_dataloader, resolve_checkpoint


def main():
    for rgcn_seed in [42, 43, 44]:
        for pool_seed in [1, 2, 3]:
            cfg = make_config(rgcn_seed, pool_seed, dropout=0.0, train_rgcn=False)
            set_seeds(cfg['seed'])

            out_dir = Path(cfg['output']['save_dir'])
            out_dir.mkdir(parents=True, exist_ok=True)
            run = cfg['output']['run_name']

            summary_path = out_dir / f"TESTING_{run}_summary.json"
            best_ckpt_path = out_dir / f"{run}_best.pt"

            #val_loader   = load_dataloader(cfg['data']['val'])
            test_loader  = load_dataloader(cfg['data']['test'])
            final_val = final_test = None
            val_greedy = test_greedy = None

            rgcn_cfg = cfg['rgcn']
            train_cfg = cfg['training']

            print(f"Loading RGCN from: {rgcn_cfg['checkpoint']}")
            rgcn_model = LinearProjRGCN(
                num_hidden_layers=rgcn_cfg['num_layers'],
                in_channels=rgcn_cfg['in_channels'],
                hidden_dim=rgcn_cfg['hidden_dim'],
                dropout=rgcn_cfg['dropout'],
            )
            rgcn_model.load_state_dict(torch.load(resolve_checkpoint(rgcn_cfg['checkpoint'])))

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


            # Prefer the checkpoint in save_dir; fall back to data/model_ckpts
            # (where the published checkpoints live) via resolve_checkpoint.
            try:
                resolved_ckpt = resolve_checkpoint(best_ckpt_path)
            except FileNotFoundError:
                resolved_ckpt = None

            if resolved_ckpt is not None:
                print(f"\nLoading best checkpoint for final eval...")
                ckpt = torch.load(resolved_ckpt)
                pool_model.load_state_dict(ckpt['pool_state_dict'])
                if ckpt.get('rgcn_state_dict') is not None:
                    rgcn_model.load_state_dict(ckpt['rgcn_state_dict'])

                #print("  edge AUPRC (val)...")
                # final_val = edge_ranking_val(
                #     rgcn_model, pool_model, val_loader,
                #     pos_threshold=train_cfg['pos_edge_threshold'],
                # )
                print("  edge AUPRC (test)...")
                final_test = edge_ranking_val(
                    rgcn_model, pool_model, test_loader,
                    pos_threshold=train_cfg['pos_edge_threshold'],
                )
                # print(f"  greedy sweep K={cfg['greedy_eval']['steps']} (val)...")
                # val_greedy = greedy_pool_eval(
                #     rgcn_model, pool_model, val_loader,
                #     num_steps_list=cfg['greedy_eval']['steps'],
                #     per_struct_steps=cfg['greedy_eval']['per_struct_steps'],
                #     threshold=cfg['greedy_eval']['threshold'],
                # )
                print(f"  greedy sweep K={cfg['greedy_eval']['steps']} (test)...")
                test_greedy = greedy_pool_eval(
                    rgcn_model, pool_model, test_loader,
                    num_steps_list=cfg['greedy_eval']['steps'],
                    per_struct_steps=cfg['greedy_eval']['per_struct_steps'],
                    threshold=cfg['greedy_eval']['threshold'],
                )

            summary = {
                'run_name': run,
                'config': cfg,
                
                #'final_val_metrics': final_val,
                'final_test_metrics': final_test,
                'val_greedy_sweep':  val_greedy,
                'test_greedy_sweep': test_greedy,
                'best_ckpt_path': str(best_ckpt_path),
                'timestamp': datetime.now().isoformat(),
            }
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)

            # ---------------------------- print ---------------------------------
            print("\n=== FINAL SUMMARY ===")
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
            if final_test is not None:
                print(f"Test edge AUPRC:   global={final_test['global_edge_auprc']:.4f}  "
                    f"per-struct={final_test['mean_per_struct_edge_auprc']:.4f}")
            if test_greedy is not None:
                print_greedy_table('Test', test_greedy)
                print_per_struct_summary('Test', test_greedy.get('per_structure', {}))

            print(f"\nSummary:    {summary_path}")
            print(f"Best ckpt:  {best_ckpt_path}")


if __name__ == '__main__':
    main()