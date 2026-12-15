"""Encoders and the transaction scorer.

Every model has the same shape: an encoder turns the snapshot graph into
account embeddings, and an MLP scores a transaction from
[h_src, h_dst, transaction features].

Encoders:
  mlp      - no message passing; ablation that sees exactly the same inputs
  gcn      - Kipf & Welling 2017, undirected graph
  sage     - Hamilton et al. 2017 (mean), undirected graph
  gat      - Velickovic et al. 2018, undirected graph
  dirsage  - our variant: separate weights for in-neighbours and out-neighbours
             (money coming in and money going out are different signals), with the account's own
             features kept apart from neighbour aggregates and all layers
             concatenated at the end. Ideas from Dir-GNN (Rossi et al. 2023)
             and H2GCN (Zhu et al. 2020), both written for heterophilic graphs,
             which fraud graphs are: fraudsters mostly transact with honest
             accounts.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import to_undirected


def mean_aggregate(h, edge_index, n, edge_weight=None):
    """Weighted mean of h[src] at each dst. edge_weight lets explainers mask edges."""
    src, dst = edge_index
    w = torch.ones(src.numel(), device=h.device) if edge_weight is None else edge_weight
    out = torch.zeros(n, h.size(1), device=h.device).index_add_(0, dst, h[src] * w[:, None])
    deg = torch.zeros(n, device=h.device).index_add_(0, dst, w)
    return out / deg.clamp(min=1e-6)[:, None]


class MLPEncoder(nn.Module):
    def __init__(self, d_in, hidden, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.out_dim = hidden

    def forward(self, x, edge_index, edge_weight=None):
        return self.net(x)


class _UndirectedEncoder(nn.Module):
    def __init__(self, conv1, conv2, out_dim, dropout):
        super().__init__()
        self.c1, self.c2, self.out_dim, self.dropout = conv1, conv2, out_dim, dropout

    def forward(self, x, edge_index, edge_weight=None):
        ei = to_undirected(edge_index, num_nodes=x.size(0))
        h = F.relu(self.c1(x, ei))
        h = F.dropout(h, self.dropout, self.training)
        return F.relu(self.c2(h, ei))


def GCNEncoder(d_in, hidden, dropout=0.2):
    return _UndirectedEncoder(GCNConv(d_in, hidden), GCNConv(hidden, hidden), hidden, dropout)


def SAGEEncoder(d_in, hidden, dropout=0.2):
    return _UndirectedEncoder(SAGEConv(d_in, hidden), SAGEConv(hidden, hidden), hidden, dropout)


def GATEncoder(d_in, hidden, dropout=0.2, heads=4):
    return _UndirectedEncoder(GATConv(d_in, hidden // heads, heads=heads),
                              GATConv(hidden, hidden, heads=1), hidden, dropout)


class DirSAGELayer(nn.Module):
    def __init__(self, d_in, d_out, norm=False):
        super().__init__()
        self.self_lin = nn.Linear(d_in, d_out)
        self.in_lin = nn.Linear(d_in, d_out, bias=False)  # who sends me money
        self.out_lin = nn.Linear(d_in, d_out, bias=False)  # who I send money to
        self.norm = nn.LayerNorm(d_out) if norm else nn.Identity()

    def forward(self, h, edge_index, edge_weight=None):
        n = h.size(0)
        h_in = mean_aggregate(h, edge_index, n, edge_weight)
        h_out = mean_aggregate(h, edge_index.flip(0), n, edge_weight)
        return F.relu(self.norm(self.self_lin(h) + self.in_lin(h_in) + self.out_lin(h_out)))


class DirSAGEEncoder(nn.Module):
    def __init__(self, d_in, hidden, dropout=0.2, layers=2, jk=True, norm=False):
        super().__init__()
        dims = [d_in] + [hidden] * layers
        self.layers = nn.ModuleList(DirSAGELayer(a, b, norm) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout, self.jk = dropout, jk
        # jumping knowledge: keep the raw account features and every layer side by side
        self.out_dim = d_in + hidden * layers if jk else hidden

    def forward(self, x, edge_index, edge_weight=None):
        h, hs = x, [x]
        for i, layer in enumerate(self.layers):
            if i:
                h = F.dropout(h, self.dropout, self.training)
            h = layer(h, edge_index, edge_weight)
            hs.append(h)
        return torch.cat(hs, dim=1) if self.jk else h


ENCODERS = {
    "mlp": MLPEncoder,
    "gcn": GCNEncoder,
    "sage": SAGEEncoder,
    "gat": GATEncoder,
    "dirsage": DirSAGEEncoder,
    "dirsage-nojk": lambda d, h, dropout=0.2: DirSAGEEncoder(d, h, dropout, jk=False),
}


class FraudModel(nn.Module):
    def __init__(self, encoder: str, d_node, d_edge, hidden=64, dropout=0.2):
        super().__init__()
        self.encoder_name = encoder
        self.encoder = ENCODERS[encoder](d_node, hidden, dropout=dropout)
        d = 2 * self.encoder.out_dim + d_edge
        self.scorer = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
                                    nn.Linear(hidden, 1))
        self.config = dict(encoder=encoder, d_node=d_node, d_edge=d_edge, hidden=hidden, dropout=dropout)

    def embed(self, x, edge_index, edge_weight=None):
        return self.encoder(x, edge_index, edge_weight)

    def score(self, h, src, dst, edge_attr):
        return self.scorer(torch.cat([h[src], h[dst], edge_attr], dim=1)).squeeze(-1)

    def forward(self, x, edge_index, src, dst, edge_attr, edge_weight=None):
        return self.score(self.embed(x, edge_index, edge_weight), src, dst, edge_attr)
