"""Temporal dataset: daily graph snapshots + the transactions to score each day.

For a transaction on day d the model may only look at
  * the graph of transactions in [d - window, d)  (snapshot taken at midnight)
  * its own online edge features (which use everything before it).
Days are split chronologically into train / val / test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .features import DAY, edge_features, snapshot
from .simulate import SimConfig, simulate


@dataclass
class Split:
    window_days: int = 7
    val_start: int = 40  # first validation day
    test_start: int = 48  # first test day


@dataclass
class DaySample:
    day: int
    x: torch.Tensor  # node features [N, F]
    edge_index: torch.Tensor  # snapshot graph [2, E]
    rows: np.ndarray  # row ids into the transaction table
    src: torch.Tensor
    dst: torch.Tensor
    edge_attr: torch.Tensor  # transaction features [B, Fe]
    y: torch.Tensor


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, a: np.ndarray) -> Scaler:
        return cls(a.mean(0), a.std(0) + 1e-6)

    def __call__(self, a):
        return ((a - self.mean) / self.std).astype(np.float32)


def load_or_simulate(data_dir: str | Path, cfg: SimConfig | None = None):
    """Simulate once and cache to parquet, including the edge features (slowest part)."""
    data_dir = Path(data_dir)
    acc_p, tx_p = data_dir / "accounts.parquet", data_dir / "transactions.parquet"
    if acc_p.exists() and tx_p.exists():
        return pd.read_parquet(acc_p), pd.read_parquet(tx_p)
    data_dir.mkdir(parents=True, exist_ok=True)
    accounts, txns = simulate(cfg)
    ef = edge_features(txns, accounts["open_ts"].to_numpy())
    txns = pd.concat([txns, pd.DataFrame(ef, columns=[f"e_{i}" for i in range(ef.shape[1])])], axis=1)
    accounts.to_parquet(acc_p)
    txns.to_parquet(tx_p)
    return accounts, txns


@dataclass
class TemporalDataset:
    accounts: pd.DataFrame
    txns: pd.DataFrame
    split: Split = field(default_factory=Split)

    def __post_init__(self):
        t = self.txns
        self.n_nodes = len(self.accounts)
        self.n_days = int(np.ceil(t["ts"].max() / DAY))
        self.open_ts = self.accounts["open_ts"].to_numpy()
        self.is_merchant = (self.accounts["kind"] == "merchant").to_numpy()
        self._cols = {c: t[c].to_numpy() for c in ("src", "dst", "ts", "amount", "channel", "new_device")}
        self.day_of = (self._cols["ts"] // DAY).astype(int)
        self.edge_raw = t[[c for c in t.columns if c.startswith("e_")]].to_numpy(np.float32)
        self.y = t["is_fraud"].to_numpy()
        self.pattern = t["pattern"].to_numpy()

        s = self.split
        self.train_days = list(range(s.window_days, s.val_start))
        self.val_days = list(range(s.val_start, s.test_start))
        self.test_days = list(range(s.test_start, self.n_days))

        self._snap = {d: self.snapshot_at(d * DAY) for d in range(s.window_days, self.n_days)}
        tr_rows = np.isin(self.day_of, self.train_days)
        self.edge_scaler = Scaler.fit(self.edge_raw[tr_rows])
        self.node_scaler = Scaler.fit(np.concatenate([self._snap[d][0] for d in self.train_days]))
        self._cache: dict[int, DaySample] = {}

    def snapshot_at(self, t_end: float):
        c = self._cols
        return snapshot(c["src"], c["dst"], c["ts"], c["amount"], c["channel"], c["new_device"],
                        t_end, self.split.window_days * DAY, self.open_ts, self.is_merchant)

    def day(self, d: int) -> DaySample:
        if d not in self._cache:
            self._cache[d] = self._sample(d, self._snap[d], np.flatnonzero(self.day_of == d))
        return self._cache[d]

    def chunk(self, t0: float, t1: float) -> DaySample:
        """Transactions in [t0, t1) scored with a snapshot taken at t0 (not cached).

        Used to train with the same refresh interval the streaming scorer will use.
        """
        ts = self._cols["ts"]
        rows = np.arange(np.searchsorted(ts, t0), np.searchsorted(ts, t1))
        return self._sample(int(t0 // DAY), self.snapshot_at(t0), rows)

    def chunks(self, days, every: float):
        for d in days:
            for t0 in np.arange(d * DAY, (d + 1) * DAY, every):
                yield self.chunk(t0, t0 + every)

    def _sample(self, d, snap, rows) -> DaySample:
        x, ei, _ = snap
        return DaySample(
            day=d,
            x=torch.from_numpy(self.node_scaler(x)),
            edge_index=torch.from_numpy(ei),
            rows=rows,
            src=torch.from_numpy(self._cols["src"][rows].astype(np.int64)),
            dst=torch.from_numpy(self._cols["dst"][rows].astype(np.int64)),
            edge_attr=torch.from_numpy(self.edge_scaler(self.edge_raw[rows])),
            y=torch.from_numpy(self.y[rows].astype(np.float32)),
        )

    def tabular(self, days):
        """Flat matrix for tree / linear baselines: [x_src, x_dst, edge features]."""
        X, y, rows = [], [], []
        for d in days:
            s = self.day(d)
            X.append(np.hstack([s.x[s.src].numpy(), s.x[s.dst].numpy(), s.edge_attr.numpy()]))
            y.append(s.y.numpy())
            rows.append(s.rows)
        return np.vstack(X), np.concatenate(y), np.concatenate(rows)

    @property
    def n_node_features(self):
        return self._snap[self.train_days[0]][0].shape[1]

    @property
    def n_edge_features(self):
        return self.edge_raw.shape[1]
