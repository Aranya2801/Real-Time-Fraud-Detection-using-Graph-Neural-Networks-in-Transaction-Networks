"""Start the API in-process, stream test transactions through it, explain one alert.

    python scripts/train.py --out artifacts/sage.pt
    python scripts/demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from fraudgnn.api import app  # noqa: E402
from fraudgnn.data import Split, load_or_simulate  # noqa: E402
from fraudgnn.features import DAY  # noqa: E402
from fraudgnn.simulate import PATTERN_NAMES  # noqa: E402


def main(n=20000, want="mule_ring"):
    _, txns = load_or_simulate("data")
    test = txns[txns.ts >= Split().test_start * DAY].head(n)
    with TestClient(app) as client:  # runs start-up: loads model, warms state with history
        print(client.get("/health").json())
        alerts, shown = 0, False
        for t in test.itertuples():
            r = client.post("/score", json={
                "src": int(t.src), "dst": int(t.dst), "ts": float(t.ts), "amount": float(t.amount),
                "channel": "p2p" if t.channel == 1 else "card", "new_device": bool(t.new_device),
            }).json()
            alerts += r["flagged"]
            if r["flagged"] and not shown and PATTERN_NAMES[t.pattern] == want:
                print(f"\ntxn {t.txn_id}: {t.src} -> {t.dst}, {t.amount:.2f}, label={PATTERN_NAMES[t.pattern]}")
                print(json.dumps(r, indent=1))
                print(json.dumps(client.get(f"/explain/{r['txn_id']}").json(), indent=1))
                shown = True
        print(f"\n{len(test)} transactions, {alerts} alerts, {int(test.is_fraud.sum())} fraud")


if __name__ == "__main__":
    main()
