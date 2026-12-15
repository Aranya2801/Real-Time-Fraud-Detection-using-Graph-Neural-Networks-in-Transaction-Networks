import pytest
import torch

from fraudgnn.models import ENCODERS, FraudModel
from fraudgnn.train import TrainConfig, predict, train_gnn


@pytest.mark.parametrize("enc", list(ENCODERS))
def test_forward_backward(enc, small_ds):
    s = small_ds.day(small_ds.train_days[0])
    m = FraudModel(enc, small_ds.n_node_features, small_ds.n_edge_features, hidden=16)
    out = m(s.x, s.edge_index, s.src, s.dst, s.edge_attr)
    assert out.shape == (len(s.rows),)
    out.sum().backward()
    assert all(p.grad is not None for p in m.encoder.parameters())


def test_training_runs(small_ds):
    model, info = train_gnn(small_ds, "sage", 0, TrainConfig(epochs=3, hidden=16))
    p, rows = predict(model, small_ds, small_ds.test_days)
    assert len(p) == len(rows) and ((p >= 0) & (p <= 1)).all()
    assert info["epochs"] <= 3


def test_directed_encoder_uses_direction():
    enc = ENCODERS["dirsage"](4, 8)
    x = torch.randn(3, 4)
    a = enc(x, torch.tensor([[0], [1]]))
    b = enc(x, torch.tensor([[1], [0]]))
    assert not torch.allclose(a, b)
