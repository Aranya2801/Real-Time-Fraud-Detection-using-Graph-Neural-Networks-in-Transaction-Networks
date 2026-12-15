"""Run every model on the synthetic benchmark and write results/.

    python scripts/benchmark.py                 # 3 seeds, all models (~25 min on a laptop CPU)
    python scripts/benchmark.py --seeds 0 --models lgbm,sage

Outputs
    results/benchmark.json      raw per-seed metrics
    results/benchmark.md        mean +- std table
    results/pr_curves.png       test PR curves (seed 0)
    results/per_pattern_ap.png  AP by fraud pattern (mean over seeds)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraudgnn.data import TemporalDataset, load_or_simulate  # noqa: E402
from fraudgnn.metrics import evaluate  # noqa: E402
from fraudgnn.plots import per_pattern_bars, pr_curves  # noqa: E402
from fraudgnn.train import (  # noqa: E402
    embeddings,
    predict,
    train_gnn,
    train_lgbm,
    train_logreg,
)

ALL = ["logreg", "lgbm-edge", "lgbm", "mlp", "gcn", "sage", "gat", "dirsage", "hybrid", "ensemble"]
LABELS = {
    "logreg": "Logistic regression",
    "lgbm-edge": "LightGBM, transaction features only",
    "lgbm": "LightGBM, transaction + account features",
    "mlp": "MLP (same inputs, no message passing)",
    "gcn": "GCN",
    "sage": "GraphSAGE",
    "gat": "GAT",
    "dirsage": "Directed SAGE + JK",
    "hybrid": "GraphSAGE embeddings -> LightGBM",
    "ensemble": "GraphSAGE + LightGBM (rank average)",
}
N_ACCOUNT_COLS = 28  # x_src (14) + x_dst (14) come first in the tabular matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--models", default=",".join(ALL))
    ap.add_argument("--plots-only", action="store_true", help="redraw the bar chart from benchmark.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    models = args.models.split(",")
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    if args.plots_only:
        results = json.loads((out / "benchmark.json").read_text())
        write_table(results, [m for m in models if any(r["model"] == m for r in results)], out / "benchmark.md")
        bars(results, out)
        return

    accounts, txns = load_or_simulate(args.data)
    ds = TemporalDataset(accounts, txns)
    Xtr, ytr, _ = ds.tabular(ds.train_days)
    Xva, yva, _ = ds.tabular(ds.val_days)
    Xte, yte, rte = ds.tabular(ds.test_days)
    pat = ds.pattern[rte]
    print(f"train {len(ytr)} ({int(ytr.sum())} fraud)  val {len(yva)} ({int(yva.sum())})  "
          f"test {len(yte)} ({int(yte.sum())})")

    results, curves = [], {}
    for seed in seeds:
        preds = {}
        sage_model = None
        for name in models:
            t0 = time.time()
            if name == "logreg":
                p = train_logreg(Xtr, ytr, seed).predict_proba(Xte)[:, 1]
            elif name == "lgbm-edge":
                sl = slice(N_ACCOUNT_COLS, None)
                p = train_lgbm(Xtr[:, sl], ytr, Xva[:, sl], yva, seed).predict_proba(Xte[:, sl])[:, 1]
            elif name == "lgbm":
                p = train_lgbm(Xtr, ytr, Xva, yva, seed).predict_proba(Xte)[:, 1]
            elif name in ("hybrid", "ensemble"):
                if sage_model is None:
                    sage_model, _ = train_gnn(ds, "sage", seed)
                if name == "hybrid":
                    E = [embeddings(sage_model, ds, d) for d in (ds.train_days, ds.val_days, ds.test_days)]
                    m = train_lgbm(np.hstack([Xtr, E[0]]), ytr, np.hstack([Xva, E[1]]), yva, seed)
                    p = m.predict_proba(np.hstack([Xte, E[2]]))[:, 1]
                else:
                    p_lgbm = preds.get("lgbm")
                    if p_lgbm is None:
                        p_lgbm = train_lgbm(Xtr, ytr, Xva, yva, seed).predict_proba(Xte)[:, 1]
                    p_sage = preds.get("sage")
                    if p_sage is None:
                        p_sage, _ = predict(sage_model, ds, ds.test_days)
                    p = (rankdata(p_lgbm) + rankdata(p_sage)) / (2 * len(p_lgbm))
            else:
                model, info = train_gnn(ds, name, seed)
                p, rows = predict(model, ds, ds.test_days)
                assert np.array_equal(rows, rte)
                if name == "sage":
                    sage_model = model
            preds[name] = p
            m = evaluate(yte, p, pat)
            m.update(model=name, seed=seed, seconds=round(time.time() - t0, 1))
            results.append(m)
            print(f"seed {seed} {name:10s} AP {m['ap']:.3f}  rec@0.1%FPR {m['rec@0.1%fpr']:.3f}  "
                  f"({m['seconds']}s)", flush=True)
            if seed == seeds[0]:
                curves[name] = p
        (out / "benchmark.json").write_text(json.dumps(results, indent=1))

    write_table(results, models, out / "benchmark.md")
    shown = [m for m in ("lgbm", "mlp", "sage", "ensemble") if m in curves]
    if shown:
        pr_curves(yte, {LABELS[m]: curves[m] for m in shown}, out / "pr_curves.png")
    bars(results, out)


def bars(results, out):
    shown = [m for m in ("lgbm", "mlp", "sage", "ensemble") if any(r["model"] == m for r in results)]
    keys = ("ap_mule_ring", "ap_card_testing", "ap_collusion")
    rows = [{"model": m, **{k: float(np.mean([r[k] for r in results if r["model"] == m])) for k in keys}}
            for m in shown]
    per_pattern_bars(rows, {m: LABELS[m] for m in shown}, out / "per_pattern_ap.png")


def write_table(results, models, path):
    cols = [("ap", "AP"), ("rec@0.1%fpr", "Recall @0.1% FPR"), ("rec@1%fpr", "Recall @1% FPR"),
            ("roc_auc", "ROC-AUC"), ("ap_mule_ring", "AP mule ring"),
            ("ap_card_testing", "AP card testing"), ("ap_collusion", "AP collusion")]
    n_seeds = len({r["seed"] for r in results})
    lines = [f"Test days 48-59, mean ± std over {n_seeds} seed(s).\n",
             "| Model | " + " | ".join(c[1] for c in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for name in models:
        rs = [r for r in results if r["model"] == name]
        cells = []
        for key, _ in cols:
            v = np.array([r[key] for r in rs])
            cells.append(f"{v.mean():.3f} ± {v.std():.3f}" if len(v) > 1 else f"{v.mean():.3f}")
        lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
