"""Occlusion explanations for a single scored transaction.

For a transaction src -> dst we ask two questions:

  1. which of the sender's / receiver's links in the current graph push the
     score up? Remove one link (all transactions between that pair) at a
     time, recompute the two embeddings, and record how much the logit drops.
  2. which transaction features matter? Set one feature at a time to its
     training mean (0 after scaling) and record the change.

This is slower than gradient saliency but model-agnostic (works for GCN,
SAGE, GAT and the directed variant alike), and the numbers mean something
an analyst can check: "without the 3 transfers from account 4113, the score
would be 0.21 instead of 0.93".

Only the 2-hop neighbourhood of {src, dst} is used. For the mean-aggregation
encoders (SAGE, directed SAGE) the two embeddings are then exactly the
full-graph ones (tests/test_explain.py checks SAGE). GCN and GAT normalise over
neighbours of neighbours, so for them the subgraph result is a close
approximation.
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.utils import k_hop_subgraph, to_undirected

from .features import EDGE_FEATURES


@torch.no_grad()
def explain(model, x, edge_index, src: int, dst: int, edge_attr: torch.Tensor,
            max_links: int = 100, top_k: int = 5) -> dict:
    model.eval()
    n = x.size(0)
    # 2 hops in either direction (directed encoders look both ways)
    nodes, _, _, _ = k_hop_subgraph(torch.tensor([src, dst]), 2, to_undirected(edge_index, num_nodes=n),
                                    num_nodes=n)
    sub_ei = _induced(edge_index, nodes, n)
    xs = x[nodes]
    s_loc = int((nodes == src).nonzero()[0, 0])
    d_loc = int((nodes == dst).nonzero()[0, 0])
    e = edge_attr.reshape(1, -1)

    def logit(ei, ea=e):
        h = model.embed(xs, ei)
        return float(model.score(h, torch.tensor([s_loc]), torch.tensor([d_loc]), ea))

    base = logit(sub_ei)

    # links touching src or dst
    touch = ((sub_ei[0] == s_loc) | (sub_ei[1] == s_loc) | (sub_ei[0] == d_loc) | (sub_ei[1] == d_loc))
    cand = touch.nonzero().flatten()[:max_links]
    links = []
    for i in cand.tolist():
        keep = torch.ones(sub_ei.size(1), dtype=torch.bool)
        keep[i] = False
        delta = base - logit(sub_ei[:, keep])
        a, b = nodes[sub_ei[:, i]].tolist()
        links.append({"from": a, "to": b, "logit_drop": round(delta, 4)})
    links.sort(key=lambda r: -r["logit_drop"])

    feats = []
    for j, name in enumerate(EDGE_FEATURES):
        e2 = e.clone()
        e2[0, j] = 0.0
        feats.append({"feature": name, "logit_drop": round(base - logit(sub_ei, e2), 4)})
    feats.sort(key=lambda r: -abs(r["logit_drop"]))

    return {
        "score": float(1 / (1 + np.exp(-base))),
        "logit": round(base, 4),
        "subgraph_nodes": int(nodes.numel()),
        "top_links": links[:top_k],
        "top_features": feats[:top_k],
    }


def _induced(edge_index, nodes, n):
    mask = torch.zeros(n, dtype=torch.bool)
    mask[nodes] = True
    keep = mask[edge_index[0]] & mask[edge_index[1]]
    remap = torch.full((n,), -1, dtype=torch.long)
    remap[nodes] = torch.arange(nodes.numel())
    return remap[edge_index[:, keep]]
