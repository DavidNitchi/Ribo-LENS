"""
Model architectures and core training/evaluation routines for the RNA
binding-site *ranking* model.

This module is the shared library imported by the runnable scripts
(run_ranking_training.py, run_ranking_testing.py, predict_binding_residues.py).
It defines three architectures:

  * ``simpleRGCN``     - a relational GCN (RGCN) backbone that produces a
                         per-residue embedding and a per-residue logit.
  * ``LinearProjRGCN`` - ``simpleRGCN`` preceded by a linear projection of the
                         input features; this is the backbone used in the paper.
  * ``PoolingModel``   - the edge-pooling *ranking head* that runs on top of a
                         (usually frozen) backbone. It scores each edge and
                         greedily contracts the highest-scoring edges to coarsen
                         the graph towards the predicted binding site.

Alongside the models it provides the machinery for the greedy edge-contraction
pooling used at train and eval time:

  * ``make_edge_labels_percents`` - soft per-edge binding labels in [0, 1].
  * ``make_x_cluster`` / ``make_y_cluster`` - recompute super-node features and
    labels after an edge contraction (size-weighted for features).
  * ``edge_bce_loss`` - the binary cross-entropy loss on edge logits.
  * ``run_epoch_RGCNPool_ranking`` - one training epoch of the pooling head
    (optionally fine-tuning the backbone).

Node features are 644-dimensional; the pooling head consumes a 257-d input
(256-d backbone embedding + 1 residue logit).
"""

import torch
from torch import Tensor

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import coalesce, scatter, softmax, remove_self_loops
import sys
from typing import Callable, List, NamedTuple, Optional, Tuple
import random
from torch_geometric.nn import BatchNorm, RGCNConv, GraphNorm

class simpleRGCN(torch.nn.Module):
    """Relational GCN backbone for per-residue binding prediction.

    An input ``RGCNConv`` projects the node features to ``hidden_dim``, followed
    by ``num_hidden_layers`` residual-free RGCN blocks (each ``RGCNConv`` +
    ``GraphNorm`` + leaky-ReLU, with optional dropout), and a final ``RGCNConv``
    that maps to a single per-residue logit. ``edge_types`` is the number of
    relation types (RNA edge labels) the RGCN convolutions distinguish.

    ``compute_embeddings`` returns the ``[N, hidden_dim]`` embedding used by the
    pooling head; ``forward`` returns the ``[N, 1]`` per-residue logit.
    """

    def __init__(self, num_hidden_layers, in_channels, hidden_dim, edge_types = 20, dropout=None):
        super(simpleRGCN, self).__init__()
        self.input_proj = RGCNConv(in_channels, hidden_dim, edge_types)
        self.num_hidden = num_hidden_layers
        self.output_proj = RGCNConv(hidden_dim, 1, edge_types)
        self.hidden_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        if dropout is None:
            self.dropout = None
        else:
            self.dropout = nn.Dropout(dropout)
        for _ in range(num_hidden_layers):
            self.hidden_layers.append(RGCNConv(hidden_dim, hidden_dim, edge_types))
            self.norms.append(GraphNorm(hidden_dim))
                 
    def compute_embeddings(self, x, edge_index, edge_attr, batch=None):
        x = F.leaky_relu(self.input_proj(x, edge_index, edge_attr))
        for i in range(self.num_hidden):
            x = self.hidden_layers[i](x, edge_index, edge_attr)
            x = F.leaky_relu(self.norms[i](x, batch))
            if self.dropout is not None:
                x = self.dropout(x)
        return x  # [N, hidden_dim]

    def forward(self, x, edge_index, edge_attr, batch=None):
            h = self.compute_embeddings(x, edge_index, edge_attr, batch)
            return self.output_proj(h, edge_index, edge_attr)  # [N, 1]
    
class LinearProjRGCN(torch.nn.Module):
    """``simpleRGCN`` backbone with a linear input projection (paper backbone).

    A ``nn.Linear`` maps the raw ``in_channels`` features to ``hidden_dim`` before
    the RGCN stack, so the RGCN itself operates entirely in ``hidden_dim``. This
    is the backbone whose checkpoint the ranking head is trained on top of.
    Exposes the same ``compute_embeddings`` / ``output_proj`` / ``forward``
    interface as ``simpleRGCN`` so the two are interchangeable downstream.
    """

    def __init__(self, num_hidden_layers, in_channels, hidden_dim, edge_types = 20, dropout=None):
        super(LinearProjRGCN, self).__init__()
        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.rgcn = simpleRGCN(num_hidden_layers, hidden_dim, hidden_dim, edge_types, dropout)
        #self.output_proj = self.rgcn.output_proj
    def compute_embeddings(self, x, edge_index, edge_attr, batch=None):
        x = F.leaky_relu(self.input_proj(x))
        x = self.rgcn.compute_embeddings(x, edge_index, edge_attr, batch)
        return x
    
    def output_proj(self, h, edge_index, edge_attr):
        return self.rgcn.output_proj(h, edge_index, edge_attr)
    
    def forward(self, x, edge_index, edge_attr, batch = None):
        h = self.compute_embeddings(x, edge_index, edge_attr, batch)
        return self.output_proj(h, edge_index, edge_attr)

    
def make_edge_labels_percents(edge_index, y_2d):
    """Soft per-edge binding label = fraction of an edge's residues that bind.

    ``y_2d`` is a 2-column tensor per node: column 0 = number of binding
    residues collapsed into that (super-)node, column 1 = total residues in it.
    For an edge, the label is (binding residues on both endpoints) / (total
    residues on both endpoints), giving a value in [0, 1]. At the residue level
    (before any pooling) this is just the mean of the two endpoints' 0/1 labels.
    """
    pos = y_2d[edge_index[0], 0] + y_2d[edge_index[1], 0]
    tot = y_2d[edge_index[0], 1] + y_2d[edge_index[1], 1]
    return (pos / tot).float()

def make_x_cluster(x, cluster_index, y_2d):
    """Recompute super-node features after an edge contraction (size-weighted).

    ``cluster_index`` maps each current node to the id of the super-node it was
    merged into. Nodes that merge in pairs get a weighted average of their
    features, weighted by each node's residue count (``y_2d[:, 1]``) so larger
    super-nodes contribute proportionally; unmerged nodes are copied unchanged.
    Returns the ``[num_super_nodes, feat_dim]`` feature matrix for the coarsened
    graph. (Note the weighting uses only the residue-count column, so the output
    does not depend on the binding labels -- predictions are valid on unlabeled
    inputs.)
    """
    new_size = torch.max(cluster_index)
    new_x = torch.zeros([int(new_size.item())+1, x.shape[1]])
    vals = torch.unique(cluster_index, sorted=True)
    for v in vals:
        idx = (cluster_index == v).nonzero()

        idx = idx.squeeze(1)
        if idx.shape[0] == 2:
            tmp_x =  x[idx].squeeze(1)
            tmp_y = y_2d[idx].squeeze(1)
            tot_1 = tmp_y[0][1]
            tot_2 = tmp_y[1][1]
            tmp_x[0] = tmp_x[0]*tot_1
            tmp_x[1] = tmp_x[1]*tot_2
            tmp_x = torch.sum(tmp_x, 0)
            tmp_x = tmp_x/(tot_1+tot_2)
        else:
            tmp_x = x[idx].squeeze(1)
        tmp_x = tmp_x.squeeze(0)
        new_x[int(v.item())] = tmp_x

    return new_x

def make_y_cluster(y_2d, cluster_index):
    """Recompute super-node labels after an edge contraction.

    Sums the 2-column ``[binding_count, total_count]`` label vectors of all nodes
    merged into the same super-node, so the coarsened graph keeps an accurate
    running tally of how many binding vs. total residues each super-node covers.
    Returns the ``[num_super_nodes, 2]`` label matrix for the coarsened graph.
    """
    new_size = torch.max(cluster_index)
    new_y_2d = torch.zeros([int(new_size.item())+1, 2])
    vals = torch.unique(cluster_index, sorted=True)
    for v in vals:
        idx = (cluster_index == v).nonzero()
        res = torch.sum(y_2d[idx], 0)
        res = res.squeeze(0)
        new_y_2d[int(v.item())] = res
        
    return new_y_2d

class UnpoolInfo(NamedTuple):
    edge_index: Tensor
    cluster: Tensor
    batch: Tensor
    new_edge_score: Tensor

class PoolingModel(torch.nn.Module):
    """

    Args:
        in_channels (int): Size of each input sample.
        min_edge_score (float): minimum score required to pool a node
        max_edge_contractions (int): on a given passs, maximum number of edges to contract
        dropout (float, optional): The probability with
            which to drop edge scores during training. (default: :obj:`0.0`)
    """
    def __init__(
        self,
        in_channels: int,
        min_edge_score: float,
        max_edge_contractions: int,
        hidden_dim: int = 128,
        dropout: Optional[float] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.min_edge_score = min_edge_score
        self.max_edge_contractions = max_edge_contractions
        if dropout is None:
            self.dropout = None
        else:
            self.dropout = nn.Dropout(dropout)
        self.input_proj = torch.nn.Linear(2 * in_channels, hidden_dim)
        #self.lin3 = torch.nn.Linear(in_channels, int(in_channels/2))
        self.output_proj = torch.nn.Linear(hidden_dim, 1)
        self.sig = torch.nn.Sigmoid()

    def update_min_edge_score(self, new_min):
        self.min_edge_score = new_min
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, UnpoolInfo]:
        r"""Forward pass.

        Args:
            x (torch.Tensor): The node features.
            edge_index (torch.Tensor): The edge indices.
            batch (torch.Tensor): The batch vector which assigns
                each node to a specific example . For now unused, but may be used for GraphNorm in the future.

        Return types:
            edge_scores: sigmoid scores for each edge
            edge_logits: scores before sigmoid
        """
        
        edge_x = torch.cat([x[edge_index[0]], x[edge_index[1]]], dim=-1)
        edge_x = F.leaky_relu(self.input_proj(edge_x))
        
        if not self.dropout is None:
            edge_x = self.dropout(edge_x)
        edge_logits = self.output_proj(edge_x).view(-1)
        edge_score = self.sig(edge_logits)
        
        
        return edge_score, edge_logits

    def merge_edges(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Tensor,
        edge_score: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, UnpoolInfo]:
        
        cluster = torch.empty_like(batch)
        
        perm: List[int] = torch.argsort(edge_score, descending=True, stable=True).tolist()
        
        # Iterate through all edges, selecting it if it is not incident to
        # another already chosen edge.
        mask = torch.ones(x.size(0), dtype=torch.bool)

        i = 0
        new_edge_indices: List[int] = []
        edge_index_cpu = edge_index.cpu()
        counter = 0
        for edge_idx in perm:
            counter += 1
            if counter > int(self.max_edge_contractions):
                #print("COUNTER LARGER THAN max_edge_contractions, break")
                break

            if edge_score[edge_idx] < self.min_edge_score:
                #print(counter, " edges were pooled")
                print(f"No remaining scores over {self.min_edge_score}, break")
                break
            
            source = int(edge_index_cpu[0, edge_idx])
            if not bool(mask[source]):
                continue

            target = int(edge_index_cpu[1, edge_idx])
            if not bool(mask[target]):
                continue

            new_edge_indices.append(edge_idx)

            cluster[source] = i
            mask[source] = False

            if source != target:
                cluster[target] = i
                mask[target] = False

            i += 1

        # The remaining nodes are simply kept:
        j = int(mask.sum())
        cluster[mask] = torch.arange(i, i + j, device=x.device)
        i += j
        # We recompute features here, but these are not actually used downstream
        # instead we use the clustering info to use a custom weighted recomputation (reweigthing based on supernode size)
        new_x = scatter(x, cluster, dim=0, dim_size=i, reduce='mean')
        new_edge_score = edge_score[new_edge_indices]
        if int(mask.sum()) > 0:
            remaining_score = x.new_ones(
                (new_x.size(0) - len(new_edge_indices), ))
            remaining_score = remaining_score*0
            new_edge_score = torch.cat([new_edge_score, remaining_score])
        new_x = new_x * new_edge_score.view(-1, 1)
        new_edge_index = coalesce(cluster[edge_index], num_nodes=new_x.size(0))
        new_batch = x.new_empty(new_x.size(0), dtype=torch.long)
        new_batch = new_batch.scatter_(0, cluster, batch)

        unpool_info = UnpoolInfo(edge_index=edge_index, cluster=cluster,
                                 batch=batch, new_edge_score=new_edge_score)
        return new_x, new_edge_index, new_batch, unpool_info

    def unpool(
        self,
        x: Tensor,
        unpool_info: UnpoolInfo,
        n: int
    ) -> Tuple[Tensor, Tensor, Tensor]:
        r"""Unpools a previous edge pooling step.

        For unpooling, :obj:`x` should be of same shape as those produced by
        this layer's :func:`forward` function. Then, it will produce an
        unpooled :obj:`x` in addition to :obj:`edge_index` and :obj:`batch`.

        Args:
            x (torch.Tensor): The node features.
            unpool_info (UnpoolInfo): Information that has been produced by
                :func:`EdgePooling.forward`.

        Return types:
            * **x** *(torch.Tensor)* - The unpooled node features.
            * **edge_index** *(torch.Tensor)* - The new edge indices.
            * **batch** *(torch.Tensor)* - The new batch vector.
        """

        pooled_inds = torch.nonzero(unpool_info.new_edge_score, as_tuple=True)[0]
        new_x = x.clone()
        new_x[pooled_inds] = unpool_info.new_edge_score[pooled_inds].view(-1, 1)
        new_x = new_x[unpool_info.cluster]
        return new_x, unpool_info.edge_index, unpool_info.batch

def edge_bce_loss(logits, targets):
    """Binary cross-entropy on edge logits against soft targets in [0, 1].

    Used in two places: (1) the BCE 'anchor' term of the training loss below, and
    (2) optionally as the validation model-selection criterion in
    run_ranking_training.py. Unlike the AUPRC criterion it needs no positive-edge
    threshold (it consumes the continuous edge labels directly). Lower is better.
    """
    return F.binary_cross_entropy_with_logits(logits, targets)

def run_epoch_RGCNPool_ranking(rgcn_model, pool_model, loader, num_iters, pool_optimizer, rgcn_optimizer=None, train_backbone=False):
    """Run one training epoch of the edge-pooling ranking head.

    For each batch:
      1. The backbone produces node embeddings and a mean-centred residue logit,
         concatenated into the pooling head's per-node input ``pool_feat``.
      2. ``num_iters`` inner iterations then repeatedly (a) score every edge and
         take a BCE step against the soft edge labels, and (b) contract a random
         number of top edges, recomputing the coarsened graph's features/labels.
         Training on progressively coarser graphs teaches the head to rank edges
         at every level of the greedy pooling it will do at eval time.

    Backbone handling: when ``train_backbone`` is True and an ``rgcn_optimizer``
    is given, the backbone is fine-tuned with a single optimizer step per batch
    (its gradient is accumulated through inner iteration 0 only, since
    ``pool_feat`` is detached afterwards); otherwise the backbone stays frozen in
    eval mode. Returns the summed training loss over the epoch.
    """
    pool_model.train()
    train_rgcn_flag = train_backbone and rgcn_optimizer is not None
    if not train_rgcn_flag:
        rgcn_model.eval()
    total_loss = 0
    for batch_data in loader:
        data = batch_data['graph']
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        batch_info = data.batch
        y = data.y
        y_edges = torch.column_stack([y, torch.ones_like(y)])

        if train_rgcn_flag:
            rgcn_model.train()
            embedding = rgcn_model.compute_embeddings(x, edge_index, edge_attr, batch_info)
            residue_scores = rgcn_model.output_proj(embedding, edge_index, edge_attr)
        else:
            rgcn_model.eval()
            with torch.no_grad():
                embedding = rgcn_model.compute_embeddings(x, edge_index, edge_attr, batch_info)
                residue_scores = rgcn_model.output_proj(embedding, edge_index, edge_attr)
        residue_scores = residue_scores - residue_scores.mean()
        pool_feat = torch.cat([embedding, residue_scores], dim=-1)

        # Zero the RGCN grad ONCE per batch. Only iteration 0 below back-props
        # into the RGCN (pool_feat is detached afterwards), so its gradient must
        # survive all inner iterations until the single rgcn_optimizer.step().
        if train_rgcn_flag:
            rgcn_optimizer.zero_grad()

        for i in range(num_iters):
            pool_optimizer.zero_grad()

            targets = make_edge_labels_percents(edge_index, y_edges)
            edge_scores, edge_logits = pool_model(pool_feat, edge_index, batch_info)

            loss = edge_bce_loss(edge_logits, targets)

            loss.backward()
            pool_optimizer.step()

            k = max(1, random.randint(1, int(targets.shape[0] * 0.10)))
            pool_model.max_edge_contractions = k
            pool_model.min_edge_score = 0.0

            _, edge_index, batch_info, unpool = pool_model.merge_edges(
                pool_feat, edge_index, batch_info, edge_scores)
            edge_index, _ = remove_self_loops(edge_index)

            pool_feat = make_x_cluster(pool_feat.detach(), unpool.cluster, y_edges)
            y_edges  = make_y_cluster(y_edges, unpool.cluster)

        if train_rgcn_flag:
            rgcn_optimizer.step()       # one RGCN step per batch, avoids stale-features
        total_loss += loss.item()
    print('EPOCH LOSS:', total_loss)
    return total_loss

# NOTE: the validation / evaluation routines (edge_ranking_val, greedy_pool_eval)
# live in run_ranking_training.py, which is where the scripts import them from.