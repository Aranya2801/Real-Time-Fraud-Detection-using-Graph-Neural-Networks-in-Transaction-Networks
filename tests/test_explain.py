import torch
from torch_geometric.utils import k_hop_subgraph, to_undirected

from fraudgnn.explain import _induced, explain
from fraudgnn.features import EDGE_FEATURES
from fraudgnn.models import FraudModel


def test_subgraph_embedding_is_exact_for_sage(small_ds):
    s = small_ds.day(small_ds.test_days[0])
    m = FraudModel("sage", small_ds.n_node_features, small_ds.n_edge_features, hidden=16).eval()
    full = m.embed(s.x, s.edge_index)
    src, dst = int(s.src[0]), int(s.dst[0])
    n = s.x.size(0)
    nodes, *_ = k_hop_subgraph(torch.tensor([src, dst]), 2, to_undirected(s.edge_index, num_nodes=n), num_nodes=n)
    sub = m.embed(s.x[nodes], _induced(s.edge_index, nodes, n))
    for node in (src, dst):
        loc = int((nodes == node).nonzero()[0, 0])
        torch.testing.assert_close(sub[loc], full[node], rtol=1e-5, atol=1e-5)


def test_explain_output(small_ds):
    s = small_ds.day(small_ds.test_days[0])
    m = FraudModel("dirsage", small_ds.n_node_features, small_ds.n_edge_features, hidden=16)
    i = int(s.y.argmax())
    out = explain(m, s.x, s.edge_index, int(s.src[i]), int(s.dst[i]), s.edge_attr[i])
    assert 0 <= out["score"] <= 1
    assert len(out["top_features"]) == 5
    assert {f["feature"] for f in out["top_features"]} <= set(EDGE_FEATURES)
    for link in out["top_links"]:
        assert int(s.src[i]) in (link["from"], link["to"]) or int(s.dst[i]) in (link["from"], link["to"])
