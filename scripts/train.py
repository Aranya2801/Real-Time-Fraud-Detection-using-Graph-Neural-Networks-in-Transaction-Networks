"""Train one GNN and save it for the streaming scorer / API.

    python scripts/train.py --model sage --out artifacts/sage.pt

The alert threshold is set on the validation days so that the false
positive rate there is 0.5%.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraudgnn import artifacts  # noqa: E402
from fraudgnn.data import TemporalDataset, load_or_simulate  # noqa: E402
from fraudgnn.metrics import evaluate  # noqa: E402
from fraudgnn.train import TrainConfig, predict, train_gnn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="sage")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/sage.pt")
    ap.add_argument("--target-fpr", type=float, default=0.005)
    ap.add_argument("--snap-every", type=float, default=None,
                    help="train on snapshots every N hours (match the serving refresh); default: daily")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    ds = TemporalDataset(*load_or_simulate(args.data))
    every = args.snap_every * 3600 if args.snap_every else None
    model, info = train_gnn(ds, args.model, args.seed, TrainConfig(snap_every=every, verbose=args.verbose))
    p_val, rows = predict(model, ds, ds.val_days, every)
    fpr, _, thr = roc_curve(ds.y[rows], p_val)
    threshold = float(thr[np.searchsorted(fpr, args.target_fpr, side="right") - 1])

    p, rows = predict(model, ds, ds.test_days, every)
    m = evaluate(ds.y[rows], p, ds.pattern[rows])
    flagged = p >= threshold
    print(f"{args.model}: {info['epochs']} epochs, best val AP {info['best_val_ap']:.3f}")
    print("test:", {k: round(v, 3) for k, v in m.items()})
    print(f"threshold {threshold:.3f}: flags {flagged.mean():.2%} of test traffic, "
          f"precision {ds.y[rows][flagged].mean():.3f}, recall {flagged[ds.y[rows] == 1].mean():.3f}")
    info = {k: v for k, v in info.items() if k != "history"}
    artifacts.save(args.out, model, ds, threshold, {"test": m, "train": info, "snap_every": every})
    print("saved", args.out)


if __name__ == "__main__":
    main()
