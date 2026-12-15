import numpy as np
import pandas as pd

from fraudgnn.features import EDGE_FEATURES, NODE_FEATURES, edge_features, snapshot


def test_edge_features_are_causal(small_data):
    """Features of a transaction must not depend on anything that happens after it."""
    accounts, txns = small_data
    open_ts = accounts["open_ts"].to_numpy()
    head = txns.iloc[:5000]
    full = edge_features(head, open_ts)
    cut = edge_features(head.iloc[:3000], open_ts)
    np.testing.assert_array_equal(full[:3000], cut)
    # and they match what load_or_simulate cached
    cached = head[[c for c in head.columns if c.startswith("e_")]].to_numpy()
    np.testing.assert_allclose(full, cached, rtol=1e-6)


def test_edge_feature_values():
    tx = pd.DataFrame({
        "src": [0, 0, 0, 2], "dst": [1, 1, 3, 1],
        "ts": [100.0, 200.0, 4000.0, 4100.0], "amount": [50.0, 12.5, 7.0, 3.0],
        "channel": [1, 1, 0, 1], "new_device": [0, 0, 1, 0],
    })
    f = edge_features(tx, np.zeros(4))
    col = {n: i for i, n in enumerate(EDGE_FEATURES)}
    assert f[0, col["new_pair"]] == 1 and f[1, col["new_pair"]] == 0
    assert f[0, col["src_out_24h"]] == 0
    assert f[2, col["src_out_24h"]] == np.float32(np.log1p(2))
    assert f[2, col["src_out_1h"]] == 0  # the two earlier ones are > 1h before
    assert f[3, col["dst_in_uniq_24h"]] == np.float32(np.log1p(1))
    assert f[0, col["is_round"]] == 1 and f[1, col["is_round"]] == 0


def test_snapshot_window():
    src = np.array([0, 0, 1, 2])
    dst = np.array([1, 1, 2, 0])
    ts = np.array([10.0, 20.0, 30.0, 500.0])
    x, ei, cnt = snapshot(src, dst, ts, np.ones(4) * 10, np.zeros(4), np.zeros(4),
                          t_end=100.0, window=85.0, open_ts=np.zeros(3), is_merchant=np.zeros(3, bool))
    # the t=500 transaction is in the future and the t=10 one is too old
    assert sorted(map(tuple, ei.T.tolist())) == [(0, 1), (1, 2)]
    assert x.shape == (3, len(NODE_FEATURES))
    assert x[0, NODE_FEATURES.index("out_cnt")] == np.float32(np.log1p(1))
