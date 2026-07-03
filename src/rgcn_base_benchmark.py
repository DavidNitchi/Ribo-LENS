"""
Train and benchmark the base RGCN backbone as a per-residue binding classifier.

This is the *first* stage of the pipeline: it trains a ``LinearProjRGCN`` to predict,
for every residue, whether it is part of a binding site (a node-level binary
classification, distinct from the edge-ranking head trained in
run_ranking_training.py). The resulting backbone checkpoint is what the ranking
head is later built on top of.

Training loop: standard BCE-with-logits over residues, evaluated on the
validation set each epoch (AUC, AUPRC, MCC, precision/recall/F1 and a confusion
matrix). The checkpoint with the best validation MCC is saved to ``save_dir``,
with early stopping after ``patience`` epochs without improvement. Run as a
script (see ``__main__``) it trains on the gerna train/val/test loaders and
reports final test-set performance.
"""

from train_ranking import simpleRGCN, LinearProjRGCN
from data_utils import load_dataloader
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import matthews_corrcoef, f1_score, accuracy_score, roc_auc_score, precision_score, recall_score, average_precision_score
from torcheval.metrics import BinaryConfusionMatrix
import os
import numpy as np

def measure_performance(model, loader):
    """Evaluate the backbone on ``loader`` and print residue-level metrics.

    Runs the model over every structure, applies a sigmoid to the per-residue
    logits, and computes threshold-free ranking metrics (AUC, AUPRC) plus
    threshold-0.5 classification metrics (confusion matrix, MCC, precision,
    recall, F1). Returns a dict with AUC, MCC, precision and F1 (MCC is the value
    used for model selection in ``run_training``).
    """
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch in loader:
            data = batch['graph']
            x = data.x
            edge_index = data.edge_index
            edge_attr = data.edge_attr
            y = data.y
            preds = torch.sigmoid(model(x, edge_index, edge_attr, batch=data.batch).squeeze())
            all_preds.append(preds)
            all_targets.append(y)
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets).long()
        AUC =  roc_auc_score(all_targets, all_preds)
        AUPRC = average_precision_score(all_targets, all_preds)
        print("AUC:", AUC)
        print("AUPRC:", AUPRC)
        # for num in np.arange(0.0, 0.5, 0.05):
        #     threshold = 0.5+num
        #     print(f"PERFORMANCE FOR SELECTING EDGES ABOVE {threshold}")
        tmp = torch.round(all_preds).long()
        #indices = tmp.nonzero()
        #print(indices)
        metric = BinaryConfusionMatrix()
        metric.update(tmp, all_targets)
        res = metric.compute()
        print(res)
        MCC = matthews_corrcoef(all_targets, tmp)
        prec = precision_score(all_targets, tmp)
        f1 = f1_score(all_targets, tmp)
        recall = recall_score(all_targets, tmp)
        print("MCC:", MCC)
        print("PREC:", prec)
        print("RECALL:", recall)
        print("F1:", f1)
    return {'AUC': AUC, 'MCC':MCC, 'prec': prec, 'f1':f1}


def run_training(max_eps, seed, in_channels, num_layers, train_loader, val_loader, test_loader, save_dir, model_name, dropout=None):
    """Train a ``LinearProjRGCN`` backbone with early stopping on validation MCC.

    Trains for up to ``max_eps`` epochs with Adam and BCE-with-logits on the
    per-residue labels. After every epoch the model is scored on ``val_loader``;
    whenever validation MCC improves, the state dict is saved to
    ``{save_dir}/{model_name}_best_val_MCC_performance.pt`` and the patience
    counter resets. Training stops early once ``patience`` (20) epochs pass with
    no improvement. Returns the model in its final (not necessarily best) state;
    reload the saved checkpoint for the best weights.
    """
    torch.manual_seed(seed)
    model = LinearProjRGCN(num_hidden_layers=num_layers, in_channels=in_channels, hidden_dim=256, dropout=dropout)
    optimizer = optim.Adam(model.parameters())
    patience = 20
    counter = 0
    best_MCC = -10
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(0, max_eps):
        epoch_loss = 0
        model.train()
        for batch in train_loader:
            data = batch['graph']
            optimizer.zero_grad()
            x = data.x
            edge_index = data.edge_index
            edge_attr = data.edge_attr
            y = data.y
            preds = model(x, edge_index, edge_attr, batch = data.batch)
            loss = criterion(preds.squeeze(), y.float())
            epoch_loss += loss.item()
            loss.backward()
            optimizer.step()
        counter += 1
        
        print(f"TOTAL LOSS FOR EPOCH {epoch}: {epoch_loss}")
        if epoch%1==0:
            #model.eval()
            print("VALIDATION")
            metrics = measure_performance(model, val_loader)
            if metrics['MCC'] > best_MCC:
                print(f"SAVING MODEL AT EPOCH {epoch}")
                torch.save(model.state_dict(), os.path.join(save_dir, model_name+'_best_val_MCC_performance.pt'))
                best_MCC = metrics['MCC']
                counter = 0
            print("TESTING")
            _ = measure_performance(model, test_loader)
        if counter >= patience:
            print("PATIENCE LIMIT REACHED STOPPING TRAINING")
            break
    return model
        
if __name__ == "__main__":
    batch_size=64
    train_loader = load_dataloader("gerna_train.pt")
    val_loader = load_dataloader("gerna_val.pt")
    test_loader = load_dataloader("gerna_test.pt")
    
    num_layers = 2
    seed_num = 0
    in_channels = 644
    dropout = 2.0
    save_dir = 'saved_models_LinearProjRGCN'
    net_info = f"RGCNx{num_layers}hidden-dim256-GraphNorm-Do-{str(int(dropout))}e-1_20patience-saveEp1_seed{seed_num}"
    model = run_training(200, seed_num, 644, num_layers, train_loader, val_loader, test_loader, save_dir, net_info, dropout=dropout/10)

    test_loader = load_dataloader("gerna_test.pt")
    
    save = torch.load(os.path.join(save_dir, net_info+'_best_val_MCC_performance.pt'))
    model.load_state_dict(save)
    measure_performance(model, test_loader)
