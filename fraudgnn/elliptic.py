"""Elliptic Bitcoin dataset (Weber et al. 2019) for a check on real data.

Download the three CSVs from Kaggle ("Elliptic Data Set") into one folder:
    elliptic_txs_features.csv   txId, time_step, 165 features (no header)
    elliptic_txs_classes.csv    txId, class  ('1' illicit, '2' licit, 'unknown')
    elliptic_txs_edgelist.csv   txId1, txId2

Task here is node classification (is this Bitcoin transaction illicit?) with
the usual temporal split: train on time steps 1-34, test on 35-49. Steps
30-34 are held out of training for early stopping.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch


@dataclass
class Elliptic:
    x: torch.Tensor  # [N, 165] standardised
    edge_index: torch.Tensor  # [2, E] directed, payer tx -> payee tx
    y: torch.Tensor  # 1 illicit, 0 licit, -1 unknown
    time_step: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray


def load_elliptic(folder: str | Path, train_until: int = 34, val_from: int = 30) -> Elliptic:
    folder = Path(folder)
    feats = pd.read_csv(folder / "elliptic_txs_features.csv", header=None)
    classes = pd.read_csv(folder / "elliptic_txs_classes.csv")
    edges = pd.read_csv(folder / "elliptic_txs_edgelist.csv")

    tx_ids = feats[0].to_numpy()
    index = pd.Series(np.arange(len(tx_ids)), index=tx_ids)
    time_step = feats[1].to_numpy()
    x = feats.iloc[:, 2:].to_numpy(np.float32)
    train_rows = time_step <= train_until
    mu, sd = x[train_rows].mean(0), x[train_rows].std(0) + 1e-6
    x = (x - mu) / sd

    cls = classes.set_index(classes.columns[0]).iloc[:, 0].astype(str).reindex(tx_ids)
    y = np.where(cls == "1", 1, np.where(cls == "2", 0, -1))
    ei = np.stack([index[edges.iloc[:, 0]].to_numpy(), index[edges.iloc[:, 1]].to_numpy()])

    labelled = y >= 0
    return Elliptic(
        x=torch.from_numpy(x.astype(np.float32)),
        edge_index=torch.from_numpy(ei.astype(np.int64)),
        y=torch.from_numpy(y),
        time_step=time_step,
        train_mask=labelled & (time_step < val_from),
        val_mask=labelled & (time_step >= val_from) & (time_step <= train_until),
        test_mask=labelled & (time_step > train_until),
    )
