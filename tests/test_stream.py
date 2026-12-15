import numpy as np

from fraudgnn.features import DAY, HOUR
from fraudgnn.stream import StreamingScorer
from fraudgnn.train import TrainConfig, predict, train_gnn


def _scorer(ds, model, every):
    return StreamingScorer(model, ds.open_ts, ds.is_merchant, ds.node_scaler, ds.edge_scaler,
                           ds.split.window_days * DAY, every)


def test_daily_refresh_matches_offline(small_ds):
    """Online and offline code paths must agree exactly when refreshing at midnight."""
    ds = small_ds
    model, _ = train_gnn(ds, "sage", 0, TrainConfig(epochs=2, hidden=16))
    offline, rows = predict(model, ds, ds.test_days)
    start = ds.test_days[0] * DAY
    sc = _scorer(ds, model, DAY)
    sc.warm_up(ds.txns[ds.txns.ts < start])
    online, lat = sc.replay(ds.txns[ds.txns.ts >= start])
    np.testing.assert_allclose(online, offline, rtol=1e-4, atol=1e-6)
    assert len(sc.refresh_times) == len(ds.test_days)
    assert np.median(lat) < 50


def test_hourly_refresh_count(small_ds):
    ds = small_ds
    model, _ = train_gnn(ds, "mlp", 0, TrainConfig(epochs=1, hidden=8))
    start = ds.test_days[-1] * DAY
    sc = _scorer(ds, model, HOUR)
    sc.warm_up(ds.txns[ds.txns.ts < start])
    day = ds.txns[ds.txns.ts >= start]
    sc.replay(day)
    hours_with_traffic = len(np.unique((day.ts // HOUR).to_numpy()))
    assert len(sc.refresh_times) == hours_with_traffic


def test_full_day_chunk_equals_daily_sample(small_ds):
    import torch

    d = small_ds.test_days[0]
    a, b = small_ds.day(d), small_ds.chunk(d * DAY, (d + 1) * DAY)
    assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index)
    assert np.array_equal(a.rows, b.rows) and torch.equal(a.edge_attr, b.edge_attr)
