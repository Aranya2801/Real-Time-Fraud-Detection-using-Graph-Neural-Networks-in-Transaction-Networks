"""Streaming scorer.

Scoring a transaction has two parts with very different costs:

  * per transaction: update the online edge features and run the small scorer
    MLP on cached account embeddings. This is the latency a payment waits for.
  * per refresh: rebuild the trailing-window graph and recompute every
    account embedding with the GNN. This runs on a timer, off the payment path.

`refresh_every` sets how stale the embeddings may get. With refresh_every = 1
day and refreshes at midnight the scorer reproduces the offline evaluation
exactly (tests/test_stream.py checks this), which is how we know the online
and offline code paths agree.
"""

from __future__ import annotations

import bisect
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .data import Scaler
from .features import DAY, OnlineEdgeFeatures, snapshot
from .models import FraudModel


@dataclass
class Scored:
    score: float
    latency_ms: float
    refreshed: bool = False


@dataclass
class StreamingScorer:
    model: FraudModel
    open_ts: np.ndarray
    is_merchant: np.ndarray
    node_scaler: Scaler
    edge_scaler: Scaler
    window: float = 7 * DAY
    refresh_every: float = DAY
    threshold: float = 0.5
    refresh_times: list = field(default_factory=list)

    def __post_init__(self):
        self.model.eval()
        self.open_ts = np.asarray(self.open_ts, dtype=float).copy()
        self.is_merchant = np.asarray(self.is_merchant, dtype=bool).copy()
        self.features = OnlineEdgeFeatures(self.open_ts)
        self.hist = {k: [] for k in ("src", "dst", "ts", "amount", "channel", "new_device")}
        self.h = None
        self.next_refresh = None
        self._graph = None

    # -- state -------------------------------------------------------------
    def register_account(self, account_id: int, is_merchant: bool, open_ts: float):
        """New accounts can show up at serving time; give them a row."""
        if account_id < len(self.open_ts):
            return
        n = account_id + 1
        self.open_ts = np.concatenate([self.open_ts, np.full(n - len(self.open_ts), open_ts)])
        self.is_merchant = np.concatenate([self.is_merchant, np.zeros(n - len(self.is_merchant), bool)])
        self.is_merchant[account_id] = is_merchant
        self.features.open_ts = self.open_ts
        self.h = None  # force a refresh so the new account has an embedding

    def warm_up(self, txns):
        """Feed history (a time-sorted DataFrame) without scoring it."""
        cols = [txns[c].to_numpy() for c in self.hist]
        for s, d, t, a, c, nd in zip(*cols):
            self._ingest(int(s), int(d), float(t), float(a), int(c), int(nd))

    def _ingest(self, src, dst, ts, amount, channel, new_device):
        f = self.features.update(src, dst, ts, amount, channel, new_device)
        self.features_last = f
        for k, v in zip(self.hist, (src, dst, ts, amount, channel, new_device)):
            self.hist[k].append(v)
        return f

    @torch.no_grad()
    def refresh(self, t: float):
        t0 = time.perf_counter()
        ts = self.hist["ts"]
        lo = bisect.bisect_left(ts, t - self.window)
        hi = bisect.bisect_left(ts, t)
        arr = {k: np.asarray(v[lo:hi]) for k, v in self.hist.items()}
        x, ei, _ = snapshot(arr["src"].astype(np.int64), arr["dst"].astype(np.int64), arr["ts"],
                            arr["amount"], arr["channel"], arr["new_device"], t, self.window,
                            self.open_ts, self.is_merchant)
        self._graph = (torch.from_numpy(self.node_scaler(x)), torch.from_numpy(ei))
        self.h = self.model.embed(*self._graph)
        self.next_refresh = (np.floor(t / self.refresh_every) + 1) * self.refresh_every
        self.refresh_times.append(time.perf_counter() - t0)

    # -- scoring -----------------------------------------------------------
    @torch.no_grad()
    def score(self, src: int, dst: int, ts: float, amount: float, channel: int,
              new_device: int = 0) -> Scored:
        refreshed = False
        if self.h is None or ts >= self.next_refresh:
            # the refresh point is the last boundary at or before ts
            self.refresh(np.floor(ts / self.refresh_every) * self.refresh_every)
            refreshed = True
        t0 = time.perf_counter()
        f = self._ingest(src, dst, ts, amount, channel, new_device)
        e = torch.from_numpy(self.edge_scaler(f[None]))
        logit = self.model.score(self.h, torch.tensor([src]), torch.tensor([dst]), e)
        p = float(torch.sigmoid(logit))
        return Scored(p, (time.perf_counter() - t0) * 1000, refreshed)

    def replay(self, txns):
        """Score a time-sorted DataFrame; returns (scores, per-txn latency in ms)."""
        cols = [txns[c].to_numpy() for c in self.hist]
        scores = np.empty(len(txns))
        lat = np.empty(len(txns))
        for i, (s, d, t, a, c, nd) in enumerate(zip(*cols)):
            r = self.score(int(s), int(d), float(t), float(a), int(c), int(nd))
            scores[i], lat[i] = r.score, r.latency_ms
        return scores, lat
