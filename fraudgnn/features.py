"""Feature computation.

Two kinds of features:

* edge (transaction) features, computed online. `OnlineEdgeFeatures.update`
  sees one transaction at a time and only uses state built from earlier
  transactions. The offline dataset is built by running the same class over
  the sorted history, so the model is trained on exactly what the streaming
  scorer will compute at serving time.

* node (account) features for a graph snapshot, computed from all
  transactions in a trailing window [t_end - window, t_end).
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

DAY = 86400.0
HOUR = 3600.0

EDGE_FEATURES = [
    "log_amount", "hour_sin", "hour_cos", "is_p2p", "new_device", "is_round",
    "src_out_1h", "src_out_24h", "src_out_amt_24h",
    "dst_in_1h", "dst_in_24h", "dst_in_amt_24h", "dst_in_uniq_24h",
    "log_gap_src", "new_pair", "src_age", "dst_age",
]

NODE_FEATURES = [
    "out_cnt", "in_cnt", "out_amt", "in_amt", "uniq_out", "uniq_in",
    "p2p_out_frac", "p2p_in_frac", "newdev_out_frac", "round_in_frac",
    "in_out_ratio", "night_out_frac", "age", "is_merchant",
]


def _is_round(amount):
    return (amount >= 10) & (np.abs(amount - np.round(amount, -1)) < 1e-6)


class OnlineEdgeFeatures:
    """Per-account rolling state over the last 24 hours."""

    def __init__(self, open_ts: np.ndarray):
        self.open_ts = np.asarray(open_ts, dtype=float)
        self.out = defaultdict(deque)  # src -> (ts, amount)
        self.inc = defaultdict(deque)  # dst -> (ts, amount, src)
        self.last_out = {}
        self.pairs = set()

    def _age_days(self, acc, ts):
        if acc < len(self.open_ts):
            return max(ts - self.open_ts[acc], 0.0) / DAY
        return 0.0  # unseen account: treat as brand new

    @staticmethod
    def _expire(q, t):
        while q and q[0][0] <= t - DAY:
            q.popleft()

    def update(self, src: int, dst: int, ts: float, amount: float, channel: int,
               new_device: int) -> np.ndarray:
        """Features for this transaction, then add it to the state."""
        qo, qi = self.out[src], self.inc[dst]
        self._expire(qo, ts)
        self._expire(qi, ts)

        o1 = sum(1 for _ in _since(qo, ts - HOUR))
        i1 = sum(1 for _ in _since(qi, ts - HOUR))
        o_amt = sum(a for _, a in qo)
        i_amt = sum(x[1] for x in qi)
        uniq = len({x[2] for x in qi})
        gap = ts - self.last_out[src] if src in self.last_out else 30 * DAY
        hour = (ts % DAY) / HOUR

        f = np.array([
            np.log1p(amount),
            np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
            float(channel == 1), float(new_device), float(_is_round(amount)),
            np.log1p(o1), np.log1p(len(qo)), np.log1p(o_amt),
            np.log1p(i1), np.log1p(len(qi)), np.log1p(i_amt), np.log1p(uniq),
            np.log1p(min(gap, 30 * DAY) / 60.0),
            float((src, dst) not in self.pairs),
            np.log1p(self._age_days(src, ts)), np.log1p(self._age_days(dst, ts)),
        ], dtype=np.float32)

        qo.append((ts, amount))
        qi.append((ts, amount, src))
        self.last_out[src] = ts
        self.pairs.add((src, dst))
        return f


def _since(q, t0):
    # deques are time ordered; walk back from the newest entry
    for item in reversed(q):
        if item[0] <= t0:
            break
        yield item


def edge_features(txns: pd.DataFrame, open_ts: np.ndarray) -> np.ndarray:
    """Run the online featuriser over a time-sorted transaction table."""
    assert txns["ts"].is_monotonic_increasing
    fe = OnlineEdgeFeatures(open_ts)
    cols = [txns[c].to_numpy() for c in ("src", "dst", "ts", "amount", "channel", "new_device")]
    out = np.empty((len(txns), len(EDGE_FEATURES)), dtype=np.float32)
    for i, (s, d, t, a, c, nd) in enumerate(zip(*cols)):
        out[i] = fe.update(int(s), int(d), float(t), float(a), int(c), int(nd))
    return out


def snapshot(src, dst, ts, amount, channel, new_device, t_end, window, open_ts, is_merchant):
    """Node features and the aggregated directed graph for [t_end - window, t_end).

    Inputs are full arrays of the history; rows outside the window are ignored.
    Returns (x [N, F] float32, edge_index [2, E] int64, edge_count [E] float32).
    """
    n = len(open_ts)
    m = (ts >= t_end - window) & (ts < t_end)
    s, d, a, c, nd = src[m], dst[m], amount[m], channel[m], new_device[m]
    hour = (ts[m] % DAY) / HOUR

    out_cnt = np.bincount(s, minlength=n).astype(float)
    in_cnt = np.bincount(d, minlength=n).astype(float)
    out_amt = np.bincount(s, a, minlength=n)
    in_amt = np.bincount(d, a, minlength=n)
    p2p_out = np.bincount(s, c == 1, minlength=n)
    p2p_in = np.bincount(d, c == 1, minlength=n)
    nd_out = np.bincount(s, nd, minlength=n)
    round_in = np.bincount(d, _is_round(a), minlength=n)
    night_out = np.bincount(s, hour < 5, minlength=n)

    pair = np.unique(s.astype(np.int64) * n + d, return_counts=True)
    ps, pd_ = pair[0] // n, pair[0] % n
    uniq_out = np.bincount(ps, minlength=n).astype(float)
    uniq_in = np.bincount(pd_, minlength=n).astype(float)

    def frac(num, den):
        return np.divide(num, den, out=np.zeros(n), where=den > 0)

    age = np.clip(t_end - open_ts, 0, None) / DAY
    x = np.stack([
        np.log1p(out_cnt), np.log1p(in_cnt), np.log1p(out_amt), np.log1p(in_amt),
        np.log1p(uniq_out), np.log1p(uniq_in),
        frac(p2p_out, out_cnt), frac(p2p_in, in_cnt), frac(nd_out, out_cnt),
        frac(round_in, in_cnt),
        np.log1p(in_amt) - np.log1p(out_amt),
        frac(night_out, out_cnt),
        np.log1p(age), is_merchant.astype(float),
    ], axis=1).astype(np.float32)
    # accounts that do not exist yet get zeros
    x[open_ts > t_end] = 0.0

    edge_index = np.stack([ps, pd_]).astype(np.int64)
    return x, edge_index, pair[1].astype(np.float32)
