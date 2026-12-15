"""Replay the test days through the streaming scorer at several refresh intervals.

    python scripts/train.py --model sage --out artifacts/sage.pt
    python scripts/train.py --model sage --snap-every 1 --out artifacts/sage_1h.pt
    python scripts/stream_replay.py --models artifacts/sage.pt,artifacts/sage_1h.pt

Question: the model is trained on graphs snapshotted at midnight. If we
recompute embeddings more often while serving, the graph includes the same
day's transactions. Does that help, and what does it cost?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraudgnn import artifacts  # noqa: E402
from fraudgnn.data import TemporalDataset, load_or_simulate  # noqa: E402
from fraudgnn.features import DAY, HOUR  # noqa: E402
from fraudgnn.metrics import evaluate  # noqa: E402
from fraudgnn.plots import freshness  # noqa: E402
from fraudgnn.stream import StreamingScorer  # noqa: E402

INTERVALS = [("24 h", DAY), ("6 h", 6 * HOUR), ("1 h", HOUR), ("15 min", 0.25 * HOUR)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="artifacts/sage.pt",
                    help="comma separated checkpoints, e.g. artifacts/sage.pt,artifacts/sage_1h.pt")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    accounts, txns = load_or_simulate(args.data)
    ds = TemporalDataset(accounts, txns)
    start = ds.test_days[0] * DAY
    history, test = txns[txns.ts < start], txns[txns.ts >= start]
    y, pattern = test["is_fraud"].to_numpy(), test["pattern"].to_numpy()

    rows = []
    for path in args.models.split(","):
        art = artifacts.load(path)
        every = art["extra"].get("snap_every")
        trained = "daily snapshots" if not every else f"{every / HOUR:g} h snapshots"
        for label, refresh in INTERVALS:
            sc = StreamingScorer(art["model"], ds.open_ts, ds.is_merchant, art["node_scaler"],
                                 art["edge_scaler"], art["window"], refresh, art["threshold"])
            sc.warm_up(history)
            p, lat = sc.replay(test)
            m = evaluate(y, p, pattern)
            flagged = p >= art["threshold"]
            rows.append({
                "trained": trained, "label": label, "refresh_sec": refresh, **m,
                "precision@thr": float(y[flagged].mean()) if flagged.any() else 0.0,
                "recall@thr": float(flagged[y == 1].mean()),
                "latency_p50_ms": float(np.percentile(lat, 50)),
                "latency_p99_ms": float(np.percentile(lat, 99)),
                "refresh_mean_ms": float(np.mean(sc.refresh_times) * 1000),
                "refreshes": len(sc.refresh_times),
            })
            r = rows[-1]
            print(f"{trained}, refresh {label:>6}: AP {r['ap']:.3f}  card testing {r['ap_card_testing']:.3f}  "
                  f"p50 {r['latency_p50_ms']:.2f} ms  p99 {r['latency_p99_ms']:.2f} ms  "
                  f"refresh {r['refresh_mean_ms']:.0f} ms x {r['refreshes']}", flush=True)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "streaming.json").write_text(json.dumps(rows, indent=1))
    lines = [
        f"Stream replay of test days ({len(test)} transactions, {int(y.sum())} fraud), GraphSAGE. "
        "Alert threshold set at 0.5% FPR on the validation days.\n",
        "| Trained on | Refresh every | AP | Recall @0.1% FPR | AP mule ring | AP card testing | AP collusion "
        "| Precision @thr | Recall @thr | Scoring p50 (ms) | Scoring p99 (ms) | Refresh (ms) |",
        "|---|---|" + "---:|" * 10,
    ]
    for r in rows:
        lines.append(
            f"| {r['trained']} | {r['label']} | {r['ap']:.3f} | {r['rec@0.1%fpr']:.3f} | {r['ap_mule_ring']:.3f} | "
            f"{r['ap_card_testing']:.3f} | {r['ap_collusion']:.3f} | {r['precision@thr']:.3f} | "
            f"{r['recall@thr']:.3f} | {r['latency_p50_ms']:.2f} | {r['latency_p99_ms']:.2f} | "
            f"{r['refresh_mean_ms']:.0f} |")
    (out / "streaming.md").write_text("\n".join(lines) + "\n")
    groups = {}
    for r in rows:
        groups.setdefault(f"trained on {r['trained']}", []).append(r)
    freshness(groups, out / "freshness.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
