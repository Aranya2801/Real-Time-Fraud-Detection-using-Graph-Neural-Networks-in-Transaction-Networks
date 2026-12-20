"""Write the data behind the browser demo (docs/index.html).

Replays the first test days through the streaming scorer with a daily refresh,
the same way the API does, and stores every score. For each alert it also runs
the occlusion explanation and keeps the alert's local graph so the page can
draw it. Nothing in the page is computed in the browser; it only plays back
what this script recorded.

    python scripts/train.py --out artifacts/sage.pt
    python scripts/export_demo.py
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraudgnn import artifacts  # noqa: E402
from fraudgnn.data import Split, load_or_simulate  # noqa: E402
from fraudgnn.explain import explain  # noqa: E402
from fraudgnn.features import DAY, EDGE_FEATURES, snapshot  # noqa: E402
from fraudgnn.simulate import PATTERN_NAMES  # noqa: E402
from fraudgnn.stream import StreamingScorer  # noqa: E402


def window_counts(s: StreamingScorer):
    """Transaction count per directed pair in the graph the embeddings came from."""
    t = s.next_refresh - s.refresh_every
    ts = s.hist["ts"]
    lo, hi = bisect.bisect_left(ts, t - s.window), bisect.bisect_left(ts, t)
    arr = {k: np.asarray(v[lo:hi]) for k, v in s.hist.items()}
    _, ei, cnt = snapshot(arr["src"].astype(np.int64), arr["dst"].astype(np.int64), arr["ts"],
                          arr["amount"], arr["channel"], arr["new_device"], t, s.window,
                          s.open_ts, s.is_merchant)
    return {(int(a), int(b)): int(c) for (a, b), c in zip(ei.T, cnt)}


def local_graph(ei, counts, src, dst, keep: set, max_nodes=36):
    """Neighbours of src and dst, plus links between those neighbours."""
    a, b = ei
    touch = (a == src) | (b == src) | (a == dst) | (b == dst)
    nb = set(a[touch].tolist()) | set(b[touch].tolist())
    # links the explanation points at go in first, then the busiest neighbours
    order = sorted(nb - {src, dst}, key=lambda v: (v not in keep, -counts.get((v, src), 0)
                                                  - counts.get((src, v), 0) - counts.get((v, dst), 0)
                                                  - counts.get((dst, v), 0)))
    nodes = [src, dst] + order[:max_nodes - 2]
    ns = set(nodes)
    inside = np.array([x in ns for x in a.tolist()]) & np.array([x in ns for x in b.tolist()])
    edges = [[int(x), int(y), counts.get((int(x), int(y)), 1)] for x, y in zip(a[inside], b[inside])]
    return nodes, edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/sage.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--out", default="docs/demo.json")
    args = ap.parse_args()

    art = artifacts.load(args.model)
    accounts, txns = load_or_simulate(args.data)
    start = Split().test_start * DAY
    s = StreamingScorer(art["model"], accounts["open_ts"].to_numpy(),
                        (accounts["kind"] == "merchant").to_numpy(), art["node_scaler"],
                        art["edge_scaler"], art["window"], DAY, art["threshold"])
    s.warm_up(txns[txns.ts < start])
    test = txns[(txns.ts >= start) & (txns.ts < start + args.days * DAY)]

    rows = {k: [] for k in ("t", "src", "dst", "amount", "p2p", "score", "pattern", "ms")}
    alerts, counts = [], None
    for t in test.itertuples():
        r = s.score(int(t.src), int(t.dst), float(t.ts), float(t.amount), int(t.channel),
                    int(t.new_device))
        if r.refreshed:
            counts = window_counts(s)
        rows["t"].append(round(float(t.ts) - start, 1))
        rows["src"].append(int(t.src))
        rows["dst"].append(int(t.dst))
        rows["amount"].append(round(float(t.amount), 2))
        rows["p2p"].append(int(t.channel))
        rows["score"].append(round(r.score, 5))
        rows["pattern"].append(int(t.pattern))
        rows["ms"].append(round(r.latency_ms, 3))
        if r.score < s.threshold:
            continue
        x, ei = s._graph
        e = torch.from_numpy(s.edge_scaler(s.features_last[None])[0])
        ex = explain(s.model, x, ei, int(t.src), int(t.dst), e, top_k=8)
        ex["top_features"] = ex["top_features"][:6]
        keep = {v for li in ex["top_links"] for v in (li["from"], li["to"])}
        nodes, edges = local_graph(ei.numpy(), counts, int(t.src), int(t.dst), keep)
        alerts.append({"i": len(rows["t"]) - 1, "explain": ex, "nodes": nodes, "edges": edges})
        print(f"alert {len(alerts):3d}  {t.src}->{t.dst}  score {r.score:.3f}  "
              f"{PATTERN_NAMES[int(t.pattern)]}", flush=True)

    used = sorted({v for a in alerts for v in a["nodes"]} | set(rows["src"]) | set(rows["dst"]))
    acc = accounts.set_index("account_id")
    out = {
        "model": art["model"].encoder_name,
        "threshold": round(float(s.threshold), 4),
        "start_day": int(Split().test_start),
        "days": args.days,
        "patterns": PATTERN_NAMES,
        "features": EDGE_FEATURES,
        "txns": rows,
        "alerts": alerts,
        # ground truth from the simulator, shown only as colours in the alert view
        "accounts": {int(v): [acc.at[v, "kind"][0], acc.at[v, "role"]] for v in used},
    }
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"{len(test)} transactions, {len(alerts)} alerts -> {args.out} "
          f"({Path(args.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
