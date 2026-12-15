from fastapi.testclient import TestClient

from fraudgnn.api import create_app
from fraudgnn.features import DAY
from fraudgnn.stream import StreamingScorer
from fraudgnn.train import TrainConfig, train_gnn


def test_api_roundtrip(small_ds):
    ds = small_ds
    model, _ = train_gnn(ds, "sage", 0, TrainConfig(epochs=1, hidden=8))
    sc = StreamingScorer(model, ds.open_ts, ds.is_merchant, ds.node_scaler, ds.edge_scaler,
                         ds.split.window_days * DAY, 3600.0, threshold=0.5)
    start = ds.test_days[0] * DAY
    sc.warm_up(ds.txns[ds.txns.ts < start])
    client = TestClient(create_app(sc))

    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/score", json={"src": 3, "dst": 510, "ts": start + 60, "amount": 42.0})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["score"] <= 1 and body["latency_ms"] >= 0

    # brand-new account gets registered instead of crashing
    n = len(sc.open_ts)
    r = client.post("/score", json={"src": n + 5, "dst": 3, "ts": start + 120, "amount": 900.0,
                                    "channel": "p2p", "new_device": True})
    assert r.status_code == 200 and len(sc.open_ts) == n + 6

    ex = client.get(f"/explain/{body['txn_id']}").json()
    assert "top_links" in ex and "top_features" in ex

    assert client.post("/score", json={"src": 1, "dst": 2, "ts": start, "amount": 5.0}).status_code == 409
    assert client.get("/explain/999").status_code == 404
