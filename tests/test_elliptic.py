import numpy as np
import pandas as pd

from fraudgnn.elliptic import load_elliptic


def test_loader_on_fake_files(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    ids = rng.permutation(np.arange(1000, 1000 + n))
    steps = np.sort(rng.integers(1, 50, n))
    feats = pd.DataFrame(np.column_stack([ids, steps, rng.normal(size=(n, 165))]))
    feats[0] = feats[0].astype(int)
    feats[1] = feats[1].astype(int)
    feats.to_csv(tmp_path / "elliptic_txs_features.csv", header=False, index=False)
    cls = rng.choice(["1", "2", "unknown"], n)
    pd.DataFrame({"txId": ids, "class": cls}).to_csv(tmp_path / "elliptic_txs_classes.csv", index=False)
    pd.DataFrame({"txId1": ids[:-1], "txId2": ids[1:]}).to_csv(tmp_path / "elliptic_txs_edgelist.csv", index=False)

    d = load_elliptic(tmp_path)
    assert d.x.shape == (n, 165)
    assert d.edge_index.shape == (2, n - 1)
    assert d.edge_index[0, 0] == 0 and d.edge_index[1, 0] == 1
    assert ((d.y.numpy() == 1) == (cls == "1")).all()
    assert not (d.train_mask & d.test_mask).any()
    assert (d.time_step[d.test_mask] > 34).all() and (d.time_step[d.train_mask] < 30).all()
