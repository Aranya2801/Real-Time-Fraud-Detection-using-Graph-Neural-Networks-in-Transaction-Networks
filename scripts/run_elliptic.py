"""Same model families on the Elliptic Bitcoin dataset.

    python scripts/run_elliptic.py --dir path/to/elliptic_bitcoin_dataset

Writes results/elliptic.md. The illicit-class F1 uses a threshold picked on
the validation steps (30-34), not 0.5, because the GNNs are trained with a
positive class weight and their scores are not calibrated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraudgnn.elliptic import load_elliptic  # noqa: E402
from fraudgnn.models import ENCODERS  # noqa: E402
from fraudgnn.train import set_seed, train_lgbm, train_logreg  # noqa: E402


class NodeClassifier(nn.Module):
    def __init__(self, encoder, d_in, hidden=64):
        super().__init__()
        self.encoder = ENCODERS[encoder](d_in, hidden)
        self.head = nn.Linear(self.encoder.out_dim, 1)

    def forward(self, x, ei):
        return self.head(self.encoder(x, ei)).squeeze(-1)


def train_node(data, encoder, seed, epochs=300, patience=30):
    set_seed(seed)
    model = NodeClassifier(encoder, data.x.size(1))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=5e-4)
    tr = torch.from_numpy(data.train_mask)
    y = data.y.float()
    pos_w = torch.tensor(float((y[tr] == 0).sum() / (y[tr] == 1).sum()))
    best, state, bad = -1, None, 0
    for _ in range(epochs):
        model.train()
        loss = F.binary_cross_entropy_with_logits(model(data.x, data.edge_index)[tr], y[tr], pos_weight=pos_w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        p = scores(model, data)
        ap = average_precision_score(data.y[data.val_mask], p[data.val_mask])
        if ap > best:
            best, state, bad = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return scores(model, data)


@torch.no_grad()
def scores(model, data):
    model.eval()
    return torch.sigmoid(model(data.x, data.edge_index)).numpy()


def report(data, p):
    yv, yt = data.y.numpy()[data.val_mask], data.y.numpy()[data.test_mask]
    prec, rec, thr = precision_recall_curve(yv, p[data.val_mask])
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    t = thr[np.argmax(f1[:-1])]
    pt = p[data.test_mask]
    return {"ap": average_precision_score(yt, pt), "f1": f1_score(yt, pt >= t),
            "f1@0.5": f1_score(yt, pt >= 0.5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--models", default="logreg,lgbm,mlp,gcn,sage,gat,dirsage")
    ap.add_argument("--out", default="results/elliptic.md")
    args = ap.parse_args()
    data = load_elliptic(args.dir)
    X, y = data.x.numpy(), data.y.numpy()
    print(f"{len(X)} txs, {data.edge_index.size(1)} edges, train {data.train_mask.sum()}, "
          f"val {data.val_mask.sum()}, test {data.test_mask.sum()}")

    rows = []
    for name in args.models.split(","):
        rs = []
        for seed in map(int, args.seeds.split(",")):
            if name == "logreg":
                p = train_logreg(X[data.train_mask], y[data.train_mask], seed).predict_proba(X)[:, 1]
            elif name == "lgbm":
                p = train_lgbm(X[data.train_mask], y[data.train_mask], X[data.val_mask],
                               y[data.val_mask], seed).predict_proba(X)[:, 1]
            else:
                p = train_node(data, name, seed)
            rs.append(report(data, p))
            print(name, seed, {k: round(v, 3) for k, v in rs[-1].items()}, flush=True)
        rows.append((name, {k: (np.mean([r[k] for r in rs]), np.std([r[k] for r in rs])) for k in rs[0]}))

    lines = ["Elliptic, test time steps 35-49.\n",
             "| Model | AP (illicit) | F1 illicit (val threshold) | F1 illicit @0.5 |", "|---|---:|---:|---:|"]
    for name, m in rows:
        cells = [f"{m[k][0]:.3f} ± {m[k][1]:.3f}" for k in ("ap", "f1", "f1@0.5")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
