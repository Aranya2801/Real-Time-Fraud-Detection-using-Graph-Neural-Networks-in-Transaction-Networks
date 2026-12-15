"""Training loops for the GNN models and the tabular baselines."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .data import TemporalDataset
from .features import DAY
from .models import FraudModel


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TrainConfig:
    hidden: int = 64
    dropout: float = 0.2
    lr: float = 3e-3
    weight_decay: float = 1e-5
    epochs: int = 60
    patience: int = 8
    pos_weight: float = 10.0
    # None: one midnight snapshot per day. Otherwise snapshots every `snap_every`
    # seconds, i.e. train with the refresh interval used at serving time.
    snap_every: float | None = None
    snaps_per_day: int = 8  # with snap_every: random snapshot times sampled per day and epoch
    accumulate: int = 8  # with snap_every: snapshots per optimiser step (hourly batches are tiny)
    verbose: bool = False


@torch.no_grad()
def predict(model: FraudModel, ds: TemporalDataset, days, snap_every=None) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ps, rows = [], []
    samples = (ds.day(d) for d in days) if snap_every is None else ds.chunks(days, snap_every)
    for s in samples:
        if len(s.rows) == 0:
            continue
        ps.append(torch.sigmoid(model(s.x, s.edge_index, s.src, s.dst, s.edge_attr)).numpy())
        rows.append(s.rows)
    return np.concatenate(ps), np.concatenate(rows)


@torch.no_grad()
def embeddings(model: FraudModel, ds: TemporalDataset, days) -> np.ndarray:
    """[h_src, h_dst] for every transaction on the given days (for the hybrid model)."""
    model.eval()
    out = []
    for d in days:
        s = ds.day(d)
        h = model.embed(s.x, s.edge_index)
        out.append(torch.cat([h[s.src], h[s.dst]], 1).numpy())
    return np.vstack(out)


def train_gnn(ds: TemporalDataset, encoder: str, seed: int = 0, cfg: TrainConfig | None = None):
    cfg = cfg or TrainConfig()
    set_seed(seed)
    model = FraudModel(encoder, ds.n_node_features, ds.n_edge_features, cfg.hidden, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    pos_weight = torch.tensor(cfg.pos_weight)
    rng = np.random.default_rng(seed)

    best, best_state, bad, history = -1.0, None, 0, []
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        losses = []
        acc = 1 if cfg.snap_every is None else cfg.accumulate
        opt.zero_grad()
        step = 0
        # one step per day: each step sees one snapshot graph and that day's transactions
        for s in _train_samples(ds, cfg, rng):
            if len(s.rows) == 0:  # quiet night-time hours
                continue
            logits = model(s.x, s.edge_index, s.src, s.dst, s.edge_attr)
            loss = F.binary_cross_entropy_with_logits(logits, s.y, pos_weight=pos_weight)
            (loss / acc).backward()
            step += 1
            if step % acc == 0:
                opt.step()
                opt.zero_grad()
            losses.append(loss.item())
        p, rows = predict(model, ds, ds.val_days, cfg.snap_every)
        val_ap = average_precision_score(ds.y[rows], p)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_ap": float(val_ap)})
        if cfg.verbose:
            print(f"[{encoder}] epoch {epoch:3d} loss {np.mean(losses):.4f} val AP {val_ap:.4f}")
        if val_ap > best:
            best, best_state, bad = val_ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_val_ap": best, "epochs": len(history), "train_sec": time.time() - t0,
                   "history": history}


def _train_samples(ds, cfg, rng):
    if cfg.snap_every is None:
        for d in rng.permutation(ds.train_days):
            yield ds.day(int(d))
        return
    slots = int(round(DAY / cfg.snap_every))
    picks = [(d, k) for d in ds.train_days for k in rng.choice(slots, min(cfg.snaps_per_day, slots), replace=False)]
    for i in rng.permutation(len(picks)):
        d, k = picks[i]
        t0 = d * DAY + k * cfg.snap_every
        yield ds.chunk(t0, t0 + cfg.snap_every)


def train_lgbm(X, y, Xval, yval, seed=0):
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=seed, verbose=-1,
    )
    model.fit(X, y, eval_set=[(Xval, yval)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def train_logreg(X, y, seed=0):
    return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=seed).fit(X, y)
